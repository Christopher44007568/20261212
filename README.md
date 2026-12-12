# 分位回归损失组件

这个项目从空仓库交付一个可独立运行的多分位 Pinball Loss 组件。它对同一批样本和多个分位点输出预测、方向状态、逐格损失、预测梯度和全局更新编号，并用稳定的 `(sample_id, quantile)` 账本与原子检查点保证断点恢复时同一分位样本只更新一次。

## 一键验证

在当前 Ubuntu 环境与 Python 3.10+ 中运行

```bash
bash run_acceptance.sh
```

脚本会执行 38 个 pytest 用例、六项端到端验收，以及 `200000` 个样本、8 个分位点的性能和内存门禁。脚本默认使用 `python3`，也可以通过 `PYTHON=/path/to/python bash run_acceptance.sh` 指定解释器；在隔离 `HOME` 的 relay 环境中，它会按当前 Python 版本自动发现 `/home/hj/.local/lib/pythonX.Y/site-packages` 下的 NumPy/pytest。标准环境也可以先安装依赖。

```bash
pip install -r requirements.txt
bash run_tests.sh
python3 acceptance.py
python3 -m quantile_regression benchmark --check --json-out artifacts/benchmark-report.json
```

最近一次 `bash run_acceptance.sh` 退出码为 0，38 个测试和六项验收全部通过。进入版本库的机器可读证据在 [verification/acceptance-report.json](verification/acceptance-report.json) 和 [verification/benchmark-report.json](verification/benchmark-report.json)；重新运行脚本会刷新 `artifacts/` 下的原始报告并复制到 `verification/`。

## 计算口径

主矩阵布局是 `predictions[i, j]` 对应第 `i` 个样本和 `quantiles[j]`。残差定义为 `r = target - prediction`。

| 残差条件 | 方向状态 | 方向码 | 单格损失 | 对预测的梯度 |
| --- | --- | --- | --- | --- |
| `r > 0`，预测低于目标 | `prediction_below_target` | `-1` | `tau * r` | `-tau` |
| `r < 0`，预测高于目标 | `prediction_above_target` | `+1` | `(1 - tau) * (-r)` | `1 - tau` |
| `r == 0`，精确边界 | `boundary` | `0` | `0` | 默认 `0` |

精确等值是 Pinball Loss 的折点，次梯度区间为 `[-tau, 1-tau]`。默认策略选择其中的 `0`，因此浮点比较不会把同一个边界单元随机分到左侧或右侧。需要复现常见 `np.where` 的单侧导数时，可以显式选择 `boundary_policy="left"`（等值取 `-tau`）或 `"right"`（等值取 `1-tau`）。三种策略都有测试和 Decimal Oracle 对拍。

返回的 `loss` 是全部 `N * Q` 个单元的平均值。`loss_by_quantile[j]` 是第 `j` 个分位在样本维上的平均损失。`gradients[i, j]` 是未归一化的单格导数；若要对报告的全局平均损失求导，将它除以 `cell_count`。

分位点允许包含 `0` 和 `1`。例如 `tau=0` 且预测低于目标时损失和梯度都为 0，`tau=1` 且预测高于目标时同样为 0，方向状态仍由残差关系确定。

## 基本 API

```python
import numpy as np
from quantile_regression import quantile_loss_batch

predictions = np.array([
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
])
targets = np.array([1.0, 3.0, 3.0])
quantiles = [0.1, 0.5]

result = quantile_loss_batch(
    predictions,
    targets,
    quantiles,
    sample_ids=["sample-0", "sample-1", "sample-2"],
    boundary_policy="zero",
)

print(result.loss)
print(result.direction_states)
print(result.loss_terms)
print(result.gradients)
print(result.update_ids)
print(result.records()[0])
```

`QuantileLossResult` 还提供 `loss_by_quantile`、`loss_by_sample`、`gradient_sum_by_quantile`、`gradient_mean_by_quantile`、`direction_counts`、`boundary_count`、`estimated_scratch_bytes` 和 `to_jsonable()`。`records()` 把每个样本-分位单元展开成一条带 `update_id`、稳定样本 ID、分位值、预测、目标、残差、方向、损失和梯度的记录。

根目录的 [quantile_loss.py](quantile_loss.py) 是同一 API 的兼容别名。

## 分批、编号与断点恢复

无状态函数只计算当前批，不携带上一批的累计状态。需要跨批编号和恢复时使用 `QuantileLossStream`。

```python
from quantile_regression import QuantileBatch, QuantileLossStream, load_checkpoint

stream = QuantileLossStream(checkpoint_dir="artifacts/checkpoint")
batch = QuantileBatch(
    batch_id="chunk-0",
    predictions=predictions[:16],
    targets=targets[:16],
    quantiles=quantiles,
    sample_ids=sample_ids[:16],
)
outcome = stream.process_batch(batch)

restored = load_checkpoint("artifacts/checkpoint/quantile-regression-checkpoint.json")
replayed = restored.process_batch(batch)
print(replayed.status)        # replayed
print(replayed.new_cell_count)  # 0
```

账本使用以下规则。

- 更新编号按规范的行主序分配，全局单调递增。空批不消耗编号。
- 每个已提交单元记录 `(sample_id, quantile) -> update_id`。不同目标值即使数值相同也不会互相去重。
- 同一批次 ID 重放时重算相同结果和原始编号，但不增加 `next_update_id`，不重复累计损失。
- 新批次复用已提交的 `(sample_id, quantile)` 会抛出 `DuplicateUpdateError`。
- 同一 `batch_id` 携带不同样本 ID、分位或数组载荷时抛出 `CheckpointError`。检查点同时保存载荷 SHA-256 指纹。
- 检查点先写临时文件、`fsync` 后原子替换。计算完成但检查点写入前丢失的尾批，会从最后一个已提交检查点重新处理一次；已经提交的尾批再次投递则走重放路径。

验收场景把 128 个样本、7 个分位切成 `32/31/33/32` 四个连续块，覆盖精确等值、`1e-12` 残差、最小非零浮点、重复目标、端点分位和尾块。恢复过程先提交前三块，重新加载检查点并重放前三块，再模拟未提交尾块的丢失重算，最后提交并再次重放尾块。恢复后拼接出的编号、方向、损失和梯度与一次性集中计算逐数组一致。

## 命令行

仓库包含一个可直接运行的夹具 [examples/quantile_batch.json](examples/quantile_batch.json)。

```bash
python3 -m quantile_regression loss \
  --input examples/quantile_batch.json \
  --output artifacts/example-output.jsonl

python3 -m quantile_regression loss \
  --input examples/quantile_batch.json \
  --checkpoint-dir /tmp/quantile-checkpoint \
  --output /tmp/quantile-result.jsonl
```

输入 JSON 可以是单个批次，也可以包含 `batches` 数组；`.jsonl` 输入按行读取多个批次。第二次使用同一 `--checkpoint-dir` 运行同一输入时，输出中的 `stream_status` 为 `replayed`，`new_cell_count` 为 0，编号保持不变。

## 精度、吞吐和内存

精度对照有三条路径。

- `quantile_loss_batch` 使用 NumPy float64 分块向量化内核。
- `quantile_loss_per_sample` 是显式逐样本、逐分位的 Python 同语义路径，也是吞吐基线。
- `central_high_precision_reference` 使用 80 位 Decimal 对 float64 输入的精确二进制值做 Oracle 校验。

最终基准使用 `200000` 个样本和 `8` 个分位，共 `1,600,000` 个单元，5 轮交错计时并取中位数，原始轮次见 [verification/benchmark-report.json](verification/benchmark-report.json)。

| 指标 | 实测 | 门槛 |
| --- | --- | --- |
| 向量化路径中位耗时 | 73.487 ms | 无 |
| 逐样本路径中位耗时 | 801.277 ms | 无 |
| 样本吞吐比 | 10.90x | `>= 1.5x` |
| 向量化吞吐 | 2,721,552 samples/s | 相对基线达标 |
| 逐样本吞吐 | 249,601 samples/s | 基准 |
| 保守临时工作区估算 | 540,800 bytes | 无 |
| 输入量 | 14,400,064 bytes | 无 |
| 临时空间占比 | 3.76% | `< 15%` |
| 损失、逐项损失、梯度最大差 | `0.0` | `< 1e-6` |
| Decimal 尾批最大误差 | `4.44e-16` | `< 1e-6` |

共享主机上还有其他并发评测任务，绝对耗时会波动；当前 Python 3.14.4 + NumPy 2.5.5 复跑的吞吐比为 `10.90x`，历史 Python 3.12 环境曾测得 `12.54x` 到 `15.1x`，均显著高于 `1.5x` 门禁。

临时空间只统计分块复用的残差缓冲、比较掩码和系数临时量，不包括必须输出的预测、残差、损失、梯度、方向和编号数组。块大小默认上限为 16384 个单元，并会根据输入字节数把保守工作区预算限制在输入量的 12% 以内，因此小负载和大分位数宽度下也不会按完整 `N x Q` 矩阵申请额外工作区。

边界方向核验和更新编号核验都在正式结果路径中执行，没有通过跳过边界单元、合并尾批或省略编号来换取速度。测试显式检查方向码、编号唯一性、恢复前后数组一致性和重复身份拒绝。

## 目录结构

```text
quantile_regression/
  core.py        # 矩阵归一化、分块 Pinball 内核、逐样本参考、Decimal Oracle
  stream.py      # QuantileBatch、更新账本、StreamOutcome、检查点读写
  benchmark.py   # 成对吞吐、内存估算、精度和门禁报告
  cli.py         # JSON/JSONL 批处理与 benchmark 命令
  errors.py      # 输入、重复更新和检查点异常
  _env.py        # 当前容器的用户站点路径兼容
tests/
  test_core.py
  test_stream_checkpoint.py
  test_performance_contract.py
acceptance.py    # 六项端到端验收并写 JSON 报告
examples/
  quickstart.py
  quantile_batch.json
run_tests.sh
run_acceptance.sh
pyproject.toml
requirements.txt
```

## 环境边界

核心数值路径依赖 NumPy，不需要编译器、PyTorch 或网络。PyTorch 不是验收依赖。`run_tests.sh` 和 `run_acceptance.sh` 会优先使用当前解释器；若缺少 NumPy/pytest，则尝试挂载当前版本对应的真实用户站点目录，并保留 `/home/hj/.local/lib/python3.12/site-packages` 作为兼容候选。标准部署执行 `pip install -r requirements.txt` 即可。
