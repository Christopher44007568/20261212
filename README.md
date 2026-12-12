# Poisson Stream Regression

零第三方依赖的 C++17 泊松回归流式训练项。它从分片顺序无关的观测中累计
充分统计量，输出逐行线性预测、对数似然、负对数似然参数梯度、整片汇总和
单调更新编号。核心计算与累计使用 `long double`。

模型为

```text
offset_i  = log(exposure_i)
eta_i     = x_i · beta + offset_i
mu_i      = exp(eta_i)
log L_i   = y_i * eta_i - mu_i - log(y_i!)
loss_i    = -log L_i
d loss_i / d beta = (mu_i - y_i) * x_i
beta      <- beta - learning_rate * mean_i(d loss_i / d beta)
```

`count` 可为 0，表示零事件但仍贡献暴露和 `mu_i`。`exposure` 必须有限且
大于 0。`exposure == 0 && count == 0` 被当作结构化占位行：会出现在诊断
计数中，但不计入有效样本、总暴露、似然或梯度。正计数配零暴露直接拒绝。
需要拒绝任何零暴露行时使用 `--reject-any-zero-exposure`。

## 构建与验证

```bash
make
./build/test_core
./build/acceptance
./build/benchmark
```

一键门禁：

```bash
bash run_tests.sh
bash run_acceptance.sh
```

`tests/acceptance.cpp` 使用独立的集中式 `long double` 参考实现，覆盖零事件、
超长暴露、极端计数、逐节点重排、检查点中断恢复和空片。要求 beta 轨迹、
线性预测、似然和梯度的最大绝对/相对误差低于 `1e-7`。

`bench/benchmark.cpp` 处理 100 万行、8 维特征，计时包含逐观测线性预测、
似然、梯度、偏移指纹、更新编号和完整行结果物化，门禁为至少 90 万观测/秒。

## 输入

CLI 接受 TSV 或空白分隔表。推荐带表头：

```text
id	count	exposure	x0	x1
r1	3	2	1	0.2
r2	0	1	1	-0.3
r3	10	100	1	0.1
```

必需列为 `count` 和 `exposure`。也可用 `offset`/`log_offset` 显式给偏移：

- 同时给 `exposure` 与 `offset` 时，二者必须一致；
- 只给 `offset` 时，由 `exp(offset)` 得到暴露；
- 缺失或非有限偏移不会回退到其他列或默认值，而是事务式拒绝整片。

`id` 缺省为行号。其余列按表头顺序作为连续特征。选项卡中的空单元格会保留
为空值并导致拒绝，不会被下一列顶替成偏移。

## CLI

评估一片：

```bash
./build/poisson-stream evaluate \
  --input examples/sample.tsv \
  --shard-id smoke \
  --dim 2 \
  --beta 0.1,-0.2 \
  --output artifacts/evaluate.json
```

暂存一片、执行一次更新并保存检查点：

```bash
./build/poisson-stream train \
  --input examples/sample.tsv \
  --shard-id smoke \
  --dim 2 \
  --beta 0.1,-0.2 \
  --learning-rate 0.05 \
  --step \
  --checkpoint-out artifacts/smoke.ckpt \
  --output artifacts/train.json
```

从检查点继续另一片并验证预期更新号：

```bash
./build/poisson-stream train \
  --checkpoint-in artifacts/smoke.ckpt \
  --input examples/next.tsv \
  --shard-id next \
  --update-number 2 \
  --step \
  --checkpoint-out artifacts/next.ckpt
```

`--update-number` 是分片所属的更新水位，不是当前已提交水位。首个非空更新
编号为 `1`；只有 `step()` 成功应用有效样本后编号才递增。空片不会改变总暴露
或更新编号。

## C++ API

```cpp
#include "poisson_stream/poisson.hpp"
using namespace poisson_stream;

Model model(std::vector<Real>{0.1L, -0.2L});
TrainerConfig config;
config.learning_rate = 0.05L;
Trainer trainer(model, config);

Shard shard;
shard.shard_id = "node-a";
shard.update_number = 1;
shard.observations = {
    {"r1", 3, 2, {1, 0.2L}},
    {"r2", 0, 1, {1, -0.3L}},
};

BatchResult batch = trainer.add_shard(shard);
StepResult step = trainer.step();
std::string checkpoint = trainer.checkpoint();
Trainer resumed = Trainer::from_checkpoint(checkpoint);
```

`Observation` 的字段为 `id`、`count`、`exposure`、`features`，并可选设置
`offset`/`has_offset`。`add_shard` 是事务式的：任何行校验、偏移绑定或分片
身份检查失败都不会改动模型、累计器或更新编号。

`BatchResult` 包含：

| 字段 | 含义 |
| --- | --- |
| `dim` / `shard_id` / `update_number` | 模型维度、分片身份和该片所属更新号 |
| `observation_count` | 输入行数，包含零暴露占位行 |
| `effective_observation_count` | 实际进入似然与梯度的正暴露行数 |
| `zero_event_count` | 有效行中 `count == 0` 的数量 |
| `zero_exposure_count` | 零暴露占位行数量 |
| `count_sum` / `exposure_sum` | 有效行的计数与暴露总和 |
| `log_likelihood_sum` | 整片对数似然 |
| `negative_log_likelihood_sum` | 整片负对数似然 |
| `gradient_sum` | 负对数似然对 beta 的梯度总和 |
| `gradient_mean` | 按有效行数归一化的梯度 |
| `offset_fingerprint` | 与分片顺序无关、绑定每行 exposure 的指纹 |
| `rows` | 逐行 `feature_score`、`offset`、`linear_predictor`、`mean`、`log_likelihood`、`gradient_factor`、`gradient` |

`StepResult` 额外返回 `beta_before`、`beta_after`、`regularized_gradient_mean`、
`applied`、`empty_step`、`shard_ids` 和单调 `update_number`。

## 乱序、恢复与重放

- 同一更新可由任意顺序的分片组成；逐片充分统计量以 `long double` 归并，
  偏移指纹以可交换的加和/异或累计。
- 每行偏移始终与同一行暴露绑定。显式 offset 和 exposure 不一致时整片拒绝。
- 检查点保存长双精度十六进制值、活动梯度、活动分片 ID、已提交更新号和
  最后提交水位，避免十进制往返误差。
- 已暂存分片、已提交分片、旧更新分片和未来更新号都会被拒绝。固定大小的
  提交过滤器可识别跨多个旧更新重放，额外状态不随观测数增长。
- 恢复不会重放旧计数；空片不会改变总暴露，也不会消耗更新编号。

训练器常驻状态只包含 `O(D)` beta/梯度和每次更新至多若干分片身份，
不保留历史观测行或逐行概率矩阵。`rows` 是调用返回的临时结果，不属于训练器状态。

## 数值边界

所有损失、梯度、计数和暴露累计使用 `long double`；零事件、`exp(-700)` 附近的
极小暴露、`exp(500)` 以上的超长暴露和 `1e14` 以上计数均走同一轨迹。JSON
使用 `max_digits10` 输出。非有限特征、负计数、负暴露、缺失偏移、维度不符
均直接失败。

验收产物写入：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`
