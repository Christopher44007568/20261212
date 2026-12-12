# Cumulative-Link Ordinal Regression

零第三方依赖的 C++17 累积连接序数回归训练项。实现面向有序标签、分片批次和可恢复训练：即使一个批次只出现部分等级，也会为**所有已声明等级**输出累积概率、类别概率、阈值稳定身份、损失与解析梯度；空级和缺级不会被压缩、补齐或改写身份。

## 解决的问题

常见错误做法只把当前批次中出现的等级当作相邻类别。这样等级 `1` 与 `3` 会被误当成相邻类别，等级 `2` 的概率质量被折叠或丢失，阈值身份也会随节点重排变化。本实现把等级全集显式声明为模型身份的一部分：

```text
levels = [100, 200, 300, 400, 500]
thresholds = [
  100|200,
  200|300,
  300|400,
  400|500
]
```

批次中未出现的等级仍占据自己的序位和相邻阈值；它在 `level_counts` 中为 `0`，在每行累积概率和类别概率中仍有完整列。未知等级直接报错，不会被自动加入。

模型为

```text
eta_i = x_i · beta
C_i,k = F(theta_k - eta_i),       k = 0 .. K-2
P(Y_i <= level_k) = C_i,k
P(Y_i = 0) = C_i,0
P(Y_i = k) = C_i,k - C_i,k-1
P(Y_i = K-1) = 1 - C_i,K-2
loss = -sum_i w_i log P(Y_i = y_i)
```

内置连接函数：`logit`、`probit`、`cauchit`、`cloglog`。默认 `logit`。

## 快速开始

```bash
make
./build/test_ordinal
./build/acceptance
./build/benchmark
```

使用示例输入：

```bash
bash examples/quickstart.sh
python3 -m json.tool artifacts/quickstart.json | head -80
```

CLI 输入是空白分隔表：

```text
# level x0 x1 weight
0 0.10 0.20 1.0
2 0.20 -0.10 2.0
4 1.00 0.40 1.0
2 0.20 -0.10 2.0
```

对应命令：

```bash
./build/ordinal-train \
  --levels 0,1,2,3,4 \
  --dim 2 \
  --link logit \
  --beta 0.3,-0.2 \
  --thresholds -1.2,-0.2,0.7,1.5 \
  --input examples/sample.tsv \
  --output artifacts/result.json
```

## C++ API

```cpp
#include "cumulative_link/ordinal.hpp"
using namespace cumulative_link;

Model model(LevelUniverse({0, 1, 2, 3, 4}), /*feature_dim=*/2);
model.beta = {0.3, -0.2};
model.thresholds = {-1.2, -0.2, 0.7, 1.5};

std::vector<Observation> batch = {
    {0, {0.10, 0.20}, 1.0, "row-a"},
    {2, {0.20, -0.10}, 2.0, "row-b"},
    {4, {1.00, 0.40}, 1.0, "row-c"},
    {2, {0.20, -0.10}, 2.0, "row-b"},  // 重复样本仍计两次
};

BatchResult result = evaluate_batch(model, batch);

// result.cumulative:        N x K, 每个等级的累积概率
// result.class_probability: N x K, 相邻累积概率差
// result.threshold_ids:     K-1 个稳定阈值身份
// result.loss_sum / loss_mean / grad_beta_sum / grad_thresholds_sum
```

分片训练和检查点：

```cpp
TrainerConfig config;
config.learning_rate = 0.03;
Trainer trainer(model, config);

for (const Shard& shard : shards) {
    BatchResult local = trainer.add_shard(shard);  // 每个观测只处理一次
}
StepResult step = trainer.step();                 // 均值梯度更新

std::string checkpoint = trainer.checkpoint();
Trainer resumed = Trainer::from_checkpoint(checkpoint);
resumed.add_shard(remaining_shard);
StepResult continued = resumed.step();
```

训练器只保留 `O(D + K + S)` 的充分统计量，其中 `D` 是特征维数、`K` 是有效等级数、`S` 是当前步骤的已暂存分片数。它不保留历史观测行，也不保留上一批的逐观测概率矩阵。调用方仍可拿到本次 `add_shard` 的完整 `BatchResult`。

## 输出契约

`BatchResult` 的关键字段：

| 字段 | 含义 |
| --- | --- |
| `level_ids` | 排序后的声明等级全集 |
| `threshold_ids` | 稳定身份，例如 `threshold:200|300`，不依赖当前批次 |
| `thresholds` | 与 `threshold_ids` 一一对应的阈值 |
| `cumulative` | `N * K` 行主序；最后一列严格为 `1` |
| `class_probability` | `N * K` 行主序；逐观测求和为 `1` |
| `loss_sum` | 加权 NLL 总和 |
| `loss_mean` | `loss_sum / weight_sum` |
| `grad_beta_sum` / `grad_beta_mean` | beta 梯度的总和 / 加权均值 |
| `grad_thresholds_sum` / `grad_thresholds_mean` | `K-1` 个阈值的梯度总和 / 加权均值 |
| `sample_loss` | 每个观测的 `w_i * NLL_i` |
| `level_counts` | 每个等级实际出现的观测数，包含零 |
| `level_weights` | 每个等级累计权重，包含零 |
| `empty_level_count` | 本批中计数为零的等级数 |
| `positive_weight_count` / `zero_weight_count` | 正权重与零权重观测数 |
| `probability_order_verified` | 所有阈值概率次序核验是否完成 |

`StepResult` 返回该步累计损失、总梯度/均值梯度、等级统计、更新后的模型和阈值身份。JSON CLI 使用 `cumulative_link.batch.v1` 或 `cumulative_link.step.v1` schema。

## 解析梯度

令 `c_k = F(theta_k - eta)`，`f_k = F'(theta_k - eta)`。对观测标签 `j`，令 `p_j` 为对应类别概率：

```text
dNLL/deta = (f_j - f_j-1) / p_j
dNLL/dtheta_j-1 += f_j-1 / p_j
dNLL/dtheta_j   -= f_j / p_j
```

边界项中缺失的 `f_-1` 或 `f_K` 取 `0`。所有损失、梯度和分片充分统计量使用 `long double` 归约；常用区间使用 double 快速路径，极端尾部自动回退到 `long double`/渐近公式。`tests/test_ordinal.cpp` 对四种连接函数逐参数做中心差分核验。

## 缺失等级与概率次序

- 声明等级全集必须唯一。排序后每个等级有稳定序位。
- 空级只表示“没有观测”，不表示“删除该级”。其计数为零，但其前后阈值仍存在。
- 缺级批次不会改变阈值数量、阈值 ID 或输出列数。
- 未知等级、负权重、非有限特征/权重、阈值数量错误都直接失败。
- 初始阈值必须严格递增。更新时只允许通过回退步长避免越序；不会排序、合并、补造或删除阈值。
- 评估时逐个观测检查 `C_0 <= C_1 <= ... <= C_K-1`。任何下降、负类别概率或无法解析的尾部差都会抛出 `ProbabilityOrderError`。

## 分片、恢复与重排

`Trainer::add_shard` 在同一暂存步骤内拒绝重复 `shard_id`，因此恢复后不能重放已经计入的分片。同一分片内部的重复样本是合法观测，会逐条计数并贡献损失/梯度；不会按样本内容去重。

分片执行顺序不影响最终充分统计量：每个分片先做数值评估，再以 `long double` 合并到 O(D+K) 累加器。节点重排、检查点中段恢复和完整集中式评估在验收中与独立 `long double` 参考对拍。

检查点保存模型、优化器配置、步骤号、全部活动累加器以及当前步骤已暂存的分片 ID。长双精度累加值使用十六进制浮点文本保存，恢复时不经过十进制舍入。分片 ID 使用十六进制编码，允许包含空白字符。

## 命令行

```text
ordinal-train --levels 0,1,2 --dim D [options]
  --input FILE          whitespace table: level x0 .. xD-1 [weight]
  --output FILE         JSON destination (default stdout)
  --link NAME           logit | probit | cauchit | cloglog
  --beta v,v            initial beta
  --thresholds v,v      initial ordered thresholds
  --step                stage one shard and apply a training step
  --shard-id ID         id of the staged shard
  --learning-rate X     default 0.1
  --l2 X                beta L2 penalty, default 0
  --checkpoint-in F     restore a partial training step
  --checkpoint-out F    save state after the operation
  --no-matrices         omit per-observation probability rows
```

恢复训练并完成剩余分片：

```bash
# 节点 A 处理前两个分片后保存半成品状态
./build/ordinal-train --checkpoint-in partial.ckpt \
  --input node-a.tsv --shard-id node-a \
  --checkpoint-out partial-2.ckpt

# 节点 B 从检查点继续，禁止重复 node-a
./build/ordinal-train --checkpoint-in partial-2.ckpt \
  --input node-b.tsv --shard-id node-b \
  --step --checkpoint-out complete.ckpt \
  --output step.json
```

CLI 的 `--levels` 是完整等级声明，不是“本批出现过的等级”。如果要保留空级，必须把它列出来。这个过程不会为了凑满矩阵而生成伪观测。

## 性能口径

`make bench` 运行 100 万观测、8 个有效等级、8 维特征的确定性工作负载。计时区间包含：

- 每个观测的全部 8 列累积概率和 8 列类别概率；
- 阈值身份与等级身份核验；
- 损失与 beta/阈值解析梯度；
- 逐观测概率次序检查；
- 完整结果矩阵物化。

当前环境（Intel Core Ultra 7 265K，g++ 15.2，单线程，`-O3`）三次运行中位数约 **3.0M 观测/秒**，门禁为 **700K 观测/秒**。基准每轮物化 1700 万个 double 值，未通过跳过尾部等级、复用样本或省略概率核验取得吞吐。

`bench/benchmark.cpp` 的工作负载包含大量重复特征、精确重复样本和所有等级的标签。空分片、缺级和零权重也由单元测试与验收覆盖。

## 正确性与验收

```bash
bash run_tests.sh       # 157 项核心检查 + 6 步集中式高精度对拍
bash run_acceptance.sh  # 清理构建、测试、验收和性能门禁
```

`tests/test_ordinal.cpp` 覆盖：

- 等级身份、空级、缺级、尾部阈值与逐等级输出；
- 四种连接函数的 beta/阈值中心差分；
- 同分特征、精确重复样本、零权重和负权重拒绝；
- 阈值相等/下降导致 `ProbabilityOrderError`；
- 空批次、单等级模型、空分片；
- 分片正序/逆序、重复 `shard_id` 拒绝；
- 检查点中段恢复、跨进程文本往返、恢复后禁止重放；
- 多步训练轨迹在节点重排后的稳定性；
- 训练器状态不随观测行数增长。

`tests/acceptance.cpp` 使用独立的集中式 `long double` 实现，对 4200 个观测、9 个声明等级、13 个分片和 6 步训练轨迹做差分。每次步骤都使用不同的分片排列，并在不同位置中断/恢复。验收要求损失、beta 梯度、阈值梯度、逐等级累积概率和模型轨迹的最大绝对差均低于 `1e-6`。

当前验收结果：

```text
max_abs_loss_error                   9.92e-13
max_abs_beta_gradient_error          3.56e-15
max_abs_threshold_gradient_error     2.33e-13
max_abs_cumulative_error             2.86e-16
max_abs_model_trajectory_error       0
passed                               true
```

完整机器可读结果写入：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`

## 项目结构

```text
include/cumulative_link/ordinal.hpp  公共模型、评估、训练和检查点接口
src/ordinal.cpp                      数值核心、分片归约、检查点
src/cli.cpp                          TSV 输入和 JSON 输出
tests/test_ordinal.cpp               核心契约与差分检查
tests/acceptance.cpp                 独立集中式高精度轨迹对拍
bench/benchmark.cpp                  百万观测性能门禁
examples/                            示例输入和一键脚本
```

## 实现边界

- 特征是稠密 `std::vector<double>`；不支持稀疏矩阵或自动微分。
- 训练项使用全批均值梯度下降。优化器和学习率策略是显式配置，不隐藏阈值补齐或概率重排。
- 空批次是合法输入，返回零损失、零梯度、全零等级计数，并保留声明的等级/阈值元数据。
- `level_weights` 和 `empty_level_count` 以观测计数判断空级；零权重观测仍算该等级出现。
- 名称中的“有效等级”指声明全集中的等级位置。状态规模随 `K` 增长，不随历史观测数增长；调用方要求逐观测矩阵时，输出本身仍为 `N * K`。
