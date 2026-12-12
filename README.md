# Monotonic Calibration

从零实现的加权非递减保序回归（weighted isotonic regression / PAVA），面向模型分数已经排序、但校准目标出现回折的场景。仓库只使用 Python 标准库，提供整批拟合、有序分片流式拟合、原子检查点与恢复、稳定分段身份、权重来源、违规位置和中断状态。

## 解决的问题

模型分数按升序排列后，校准曲线仍可能因为标签噪声、重复分数、极端权重或分片边界而出现下降。普通实现常见的问题包括：

- 只返回平均拟合值，无法核对单调区间是否错位。
- 恢复后按当前栈位置重新编号，同一个真实平台得到不同 `segment_id`。
- 分片各自做 PAVA，边界样本或高权重尾样本被遗漏。
- 合并段时复用旧权重，或把不同来源的权重混在一起。
- 为了平滑修改 PAVA 结果，制造人为回折或改变最优解。

本实现的热路径是增量 PAVA。每个新样本形成一个块，随后只与左侧相邻块比较；当左侧加权均值不大于右侧时停止。违反单调的合并会记录完整块范围和均值，最终所有段值严格满足非递减。

## 快速开始

```bash
python3 examples/quickstart.py
python3 -m unittest discover -s tests -v
bash run_acceptance.sh
```

一键验收会运行 13 个单元测试、120 组随机分块/恢复/高精度参考对拍、边界陷阱和百万样本性能门禁，并写入：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`
- `artifacts/unittest.log`
- `artifacts/acceptance-run.log`

当前验收环境为 Ubuntu 24.04、Python 3.12.3、16 vCPU 容器。最近一次完整验收中，14 个单元测试全部通过，120 组随机审计对精确有理参考的最大误差为 `3.33e-16`，分块恢复与整批结果的逐值差异为 `0`，身份不匹配数为 `0`；百万样本流式 PAVA 摄入中位速率约 `1.09e6` 样本/秒，核心 PAVA 约 `1.21e6` 样本/秒，高于 `800000` 门禁。具体数字以本次生成的 `artifacts/acceptance-report.json` 为准。

## Python API

### 整批拟合

```python
from monotonic_calibration import fit_monotonic

result = fit_monotonic(
    features=[0.0, 0.1, 0.2, 0.3, 0.4],
    targets=[0.9, 0.1, 0.2, 0.8, 0.7],
    weights=[1.0, 2.0, 1.0, 3.0, 100.0],
    weight_sources=["score-shard-a", "score-shard-a", "score-shard-a", "tail", "tail"],
    queries=[0.15, 0.35],
)

print(result.fitted_values)
print(result.predictions)
print(result.segments)
print(result.violations)
print(result.monotonicity)
print(result.to_json())
```

`fit_monotonic` 默认要求或自动稳定排序 `features`。如果输入本身已经升序，会直接按提供顺序处理；如果输入乱序，会按 `(feature, original_index)` 稳定排序，并把 `fitted_values` 对齐回原始输入顺序。段索引始终使用排序后的全局序列位置。

### 流式分片与恢复

```python
import json
from monotonic_calibration import MonotonicCalibrationSession

session = MonotonicCalibrationSession(job_id="calibration-20261212")

for chunk in chunks:
    session.add_batch(
        chunk["features"],
        chunk["targets"],
        chunk.get("weights"),
        source_id=chunk.get("source_id", "shard"),
        source_ids=chunk.get("weight_sources"),
        batch_id=chunk.get("batch_id"),
    )

checkpoint = session.suspend(reason="worker-restart")
restored = MonotonicCalibrationSession.from_checkpoint(checkpoint)

# 也可以写文件并在新进程中恢复：
session.save_checkpoint("artifacts/checkpoint.json")
restored = MonotonicCalibrationSession.load_checkpoint("artifacts/checkpoint.json")

result = restored.finish(queries=new_scores)
assert result.interruption["state"] == "recovered"
```

空分片可以安全传入，只增加 `empty_batches`，不改变 PAVA 栈、全局位置、违规编号或检查点块身份。流式会话要求每个分片内部非递减，并且下一片的首个特征不小于上一片最后一个特征，与“模型分数排序正确”的输入契约一致。

## 输出契约

`MonotonicFit.to_dict()` 返回以下顶层字段。

| 字段 | 含义 |
| --- | --- |
| `fitted_values` | 每个训练样本的 PAVA 拟合值。整批乱序输入时对齐原始输入；流式结果按有序流位置排列。 |
| `predictions` | 传入 `queries` 时的查询预测；未传查询时等于 `fitted_values`。 |
| `segments` | 最终单调平台，按从左到右顺序排列。 |
| `violations` | PAVA 解析过的严格下降事件，包含位置、两侧块范围、合并前均值和合并序号。 |
| `monotonicity` | 最终段值单调性检查、最大下降量和边界数。 |
| `interruption` | `complete`、`interrupted` 或 `recovered`，以及恢复次数和检查点 ID。 |
| `stats` | 样本数、正权重样本数、零权重样本数、段数、合并数、违规数和当前栈块数。 |

每个 `segment` 包含：

- `ordinal`：最终从 0 开始的单调区间序号。
- `segment_id`：最终序号形式，例如 `segment-0001`。
- `stable_id`：由全局端点生成的稳定身份，例如 `M000000000003-M000000000004`。
- `start_index`、`end_index`：该平台覆盖的全局样本范围。
- `feature_start`、`feature_end`：块内贡献样本的最小和最大特征。
- `value`：加权均值，即该段的精确 PAVA 拟合值。
- `weight_sum`、`weighted_target_sum`：块内权重和与 `sum(w*y)`。
- `member_count`：覆盖的全局位置数。
- `weight_sources`：按来源标签聚合的 `source_id`、`weight_sum` 和 `sample_count`。

`stable_id` 不依赖 Python 对象地址、栈分配序号或恢复后的枚举顺序。一个块因违规与相邻块合并后，新块使用并集端点生成新的稳定键；最终全量拟合、任意切分和检查点恢复得到相同的最终段键、范围、数值和顺序。

违规事件中的 `position` 是右侧块首个样本的全局索引。级联合并会产生多条事件，每条都保留合并前的左右块范围，因此可以定位到最初回折和后续区间重组。

## 等值与重复特征约定

默认 `merge_equal=True`。当相邻 PAVA 块的加权均值在 binary64 比较中相等时，也合并为同一个最大常数平台。等值合并不改变最优加权平方误差，只把没有实际变化的相邻块表达为一个区间。需要保留严格 PAVA 的等均值相邻块时，传入 `merge_equal=False`。

重复特征按稳定输入顺序作为不同样本进入 PAVA。若同一特征跨越多个分片，分片顺序必须保持全局稳定顺序；检查点保存全部活动块聚合，因此跨片重复特征的结果与一次性整批排序后 PAVA 完全一致。

权重为 `0` 的样本不参与加权目标和 PAVA 块均值，但仍占用全局位置；结果物化时按确定性的左平台规则分配到相邻最终段。若所有权重均为零，返回一个常数段并在统计中标记 `zero_weight_only`。

## 预测规则

默认使用左步长规则：查询 `q` 映射到最后一个 `feature_start <= q` 的段。两个训练特征之间的空隙归左侧平台；低于训练特征范围时裁剪到首段，高于范围时裁剪到末段。

```python
result.predict(0.25)
result.predict([0.1, 0.5, 0.9], boundary="left", out_of_bounds="clip")
result.predict([10.0], out_of_bounds="raise")
```

`boundary="right"` 使用段末端阈值的 `bisect_left` 规则。`out_of_bounds` 支持 `clip`、`nan` 和 `raise`。

## 命令行

JSON 整批输入：

```bash
python3 -m monotonic_calibration fit \
  --input examples/case.json \
  --output artifacts/result.json
```

输入 JSON 支持 `features/x/scores`、`targets/y/labels`、`weights/w`、`weight_sources/sources` 和 `queries`。

分片与检查点输入可以使用 `chunks`：

```json
{
  "job_id": "demo",
  "merge_equal": true,
  "queries": [0.15, 0.55],
  "chunks": [
    {"features": [0, 0.1], "targets": [0.9, 0.1], "source_id": "a"},
    {"features": [0.2, 0.3], "targets": [0.2, 0.8], "source_id": "b"}
  ]
}
```

JSONL 输入中每行是一个分片记录：

```bash
python3 -m monotonic_calibration fit --input shards.jsonl --output result.json
```

性能基准：

```bash
python3 -m monotonic_calibration benchmark --n 1000000 --rounds 3 --chunks 100
```

## 性能与成本口径

热路径使用并行数组保存活动块，而不是为每个样本创建长期对象。PAVA 的总合并次数为 `O(n)`，每次合并删除一个栈块；活动状态大小等于当前存活段数，最终状态块数就是真实拐点形成的平台数。

基准工作负载包含确定性 LCG 分数、周期性下降和末尾 `1e6` 高权重样本，并故意产生约 `999120` 条严格合并审计事件。报告分别记录：

- `core_pava_samples_per_second`：直接调用 PAVA 核心。
- `stream_add_samples_per_second`：会话分片校验、顺序检查和增量 PAVA。
- `finish_median_seconds`：段、拟合数组和公开违规对象物化。
- `end_to_end_samples_per_second`：包含 `finish`，但不包含最终 JSON 序列化和写盘。

性能门禁绑定 `stream_add_samples_per_second >= 800000`。拐点、块身份和权重来源的聚合与核验都在同一热路径和验收对拍中计入成本，没有通过跳过尾样本、跳过违规记录或减少身份核验来提速。

## 正确性验证

`tests/test_contract.py` 使用标准库 `unittest`，共 14 个用例，覆盖：

- 已知加权回折、期望拟合值和违规位置。
- 单调输入、同分目标、空输入和空分片。
- 重复特征及跨分片稳定身份。
- `1e-300` 到 `1e12` 极端权重和不被删除的高权重尾样本。
- 随机 40 组分块、检查点文件恢复和两代检查点。
- 120 组验收随机审计，与 `Fraction` 精确有理 PAVA 比较。
- 恢复结果与未中断分块结果的完整来源签名一致。
- 全部权重按最终段和来源分区，不跨段复用，高权重尾样本只计入一次。
- 查询步长、越界策略和 CLI JSON 往返。

验收中的随机审计要求高精度参考误差低于 `1e-8`，实际最大误差约 `3.3e-16`；分块恢复与整批结果的浮点列表完全相等，段键和权重来源签名零 mismatch。

## 项目结构

```text
monotonic_calibration/
  pava.py        # 加权 PAVA、紧凑状态、结果数据契约和预测
  session.py     # 有序分片会话、检查点、恢复和中断状态
  cli.py         # JSON/JSONL 命令行
  benchmark.py    # 确定性百万样本基准
  __main__.py    # python -m monotonic_calibration
tests/test_contract.py
examples/quickstart.py
acceptance.py
run_tests.sh
run_acceptance.sh
pyproject.toml
```

## 实现边界

该功能不依赖 NumPy、SciPy、pytest 或编译器，clone 后使用 Python 3.10+ 即可运行。算法只执行满足非递减约束所需的 PAVA 池化，不做额外平滑，不修改输入数组，不删除任何正权重样本，也不会在合并后把某一段的权重复用到另一段。
