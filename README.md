# 交叉相关滞后扫描审计（Cross Lag Audit）

这是一个零第三方运行时依赖的 Python 工程，用于日志流与指标流的交叉相关滞后扫描。它以时间点身份而非分片到达顺序确定对齐关系，为每个滞后独立计算 Pearson 系数、有效重叠数、样本范围和置信状态，并支持任意顺序的分片合并。

## 解决的问题

日志和指标通常有不同采样尺度。直接按数组下标做滞后会把“第 k 个样本”误认为相同物理时间偏移，分片重排后还会让最佳滞后落到错误位置。本工程的口径是：

- 有时间戳时，先把两条流放到同一个公共时间刻度，再按时间点身份对齐。
- 没有时间戳时，才使用样本序号作为身份。
- 每个滞后只使用该偏移下真实匹配的样本，分母和有效重叠数都属于当前滞后。
- 分片先携带稳定身份归并，再执行一次全局扫描，不平均各分片的局部系数。
- 超出真实长度或时间范围的滞后保留输出但 `effective_overlap_count=0`、`coefficient=null`，不会伪造结果。

## 滞后方向

默认约定 `lag = right_time_key - left_time_key`。

对于纯序列，滞后 `k` 配对 `left[i]` 与 `right[i+k]`。正滞后表示右侧指标流的对应样本发生得更晚。若指标是日志信号延迟 `d` 秒后的版本，则最佳滞后为 `+d`。

时间戳模式下，`lag` 是公共刻度上的整数 tick。输出同时给出 `lag_seconds`。例如公共 tick 为 1 秒时，`lag=12` 表示 12 秒偏移。

## 统计口径

对滞后 `k` 的 `n_k` 对有效样本 `(x_i, y_i)`，计算：

```text
r_k = Σ(x_i - mean_x)(y_i - mean_y)
      / sqrt(Σ(x_i - mean_x)^2 · Σ(y_i - mean_y)^2)
```

实现使用每个滞后独立的 Welford 累加器。C++ 热核使用 `long double` 中间累加，Python 后备路径使用同口径 float Welford。独立参考实现使用 `Fraction` 精确有理累加和 80 位 `Decimal` 开方，用于差分验收。

该系数对统一平移和非零等比例缩放不变。正数缩放保持排序，单侧负数缩放只改变系数符号，`best_abs_coefficient` 选择仍保持同一最强对齐方向。

### 边界状态

| 情况 | `state` | 系数 | 置信状态 |
| --- | --- | --- | --- |
| 没有匹配对 | `no_overlap` | `null` | `unavailable` |
| 只有一对 | `single_overlap` | `null` | `unavailable` |
| 左侧重叠值无方差 | `constant_left` | `null` | `unavailable` |
| 右侧重叠值无方差 | `constant_right` | `null` | `unavailable` |
| `n=2` 且两列均变化 | `ok` | `+1` 或 `-1` | `low` |
| 普通可计算滞后 | `ok` | `[-1, 1]` | `low/medium/high` |

置信等级是显式审计策略。`n < 8` 为 `low`。否则使用 Student t 双侧 p 值，`p >= 0.05` 为 `low`，`p < 0.05` 为 `medium`。当 `n >= 30`、`p < 0.01` 且 `abs(r) >= 0.70` 时为 `high`。报告同时输出 t 统计量、自由度、p 值和 Fisher z 区间，方便复核。

最佳滞后先比较绝对系数。若多个滞后的系数在 `1e-12` 内等价，则优先选择有效重叠数更大的滞后，再选择更接近 0 的滞后，最后在 `±k` 平局中选择负滞后。该规则对分片顺序和后端实现稳定。

## 重复时间点

默认 `duplicate_policy="ordered_occurrence"`。同一时间键内按稳定的分片身份、分片内序号或记录顺序排列，第 `r` 个左侧重复观测与第 `r` 个右侧重复观测配对，数量取两边重复组的较小值。

`duplicate_policy="cartesian"` 会把同一时间身份下的所有左右记录两两配对，因此重复记录作为独立观测计入乘积。两种策略都会输出精确的 `effective_overlap_count`，验收分别覆盖。

## 快速开始

环境要求 Python 3.10+ 和可选的 g++/clang++。仓库已包含当前 x86_64 Linux 的预编译 C++ 共享库。重新构建内核：

```bash
bash scripts/build_native.sh
```

运行全部单元测试：

```bash
python3 -m unittest discover -s tests -v
```

运行完整验收、高精度矩阵、CLI 检查和性能门禁：

```bash
bash run_acceptance.sh
```

性能基准也可以单独运行：

```bash
python3 benchmark.py --pairs 4000000 --rounds 5 \
  --output reports/benchmark-report.json
```

## Python API

### 纯序列

```python
from cross_lag_audit import scan_lags

x = [0, 1, 4, 9, 16, 25]
y = [0, 0, 0, 1, 4, 9]

report = scan_lags(x, y, lag_min=-2, lag_max=5)

for item in report.lags:
    print(item.lag, item.coefficient, item.effective_overlap_count,
          item.confidence_status, item.sample_range)

print(report.best_lag, report.best_coefficient, report.best_confidence_status)
print(report.to_dict())
```

### 不同采样尺度的时间戳流

```python
import math
from cross_lag_audit import scan_lags

logs = {
    "times": list(range(40)),
    "values": [math.sin(i * 0.37) for i in range(40)],
}
metrics = {
    "times": [12 + 4 * i for i in range(8)],
    "values": [logs["values"][4 * i] for i in range(8)],
}

report = scan_lags(
    logs,
    metrics,
    lag_min=-8,
    lag_max=24,
    tick_seconds=1,
    backend="native",
)

assert report.best_lag == 12
assert report.get(12).effective_overlap_count == 8
```

也可以让程序从时间戳间隔自动推断公共 tick。十进制时间戳会通过 `Decimal` 处理。若显式提供 `tick_seconds`，不在网格上的时间戳会抛出 `TimeGridError`。

### 分片合并

```python
from cross_lag_audit import LagScanSession

session = LagScanSession(
    lag_min=-25,
    lag_max=25,
    tick_seconds=1,
    backend="native",
)

for shard in shards_in_arbitrary_order:
    session.add_shard(
        left={"times": shard["log_times"], "values": shard["log_values"]},
        right={"times": shard["metric_times"], "values": shard["metric_values"]},
        shard_id=shard["shard_id"],
    )

report = session.finish()
```

分片可以按任意顺序提交。每个分片可以只包含左流或右流，也可以同时包含两条流的片段。`LagScanSession.merge(other)` 可合并两个会话的原始身份记录。最终报告与把所有分片按时间身份归并后的整批扫描一致。

### 高精度参考

```python
from cross_lag_audit import reference_lag_scan, select_reference_best

reference = reference_lag_scan(x, y, lag_min=-10, lag_max=10)
best = select_reference_best(reference)
```

## CLI

从 JSON 任务文件运行：

```bash
python3 -m cross_lag_audit scan \
  --job examples/job.json \
  --output /tmp/report.json \
  --pretty
```

从两个 CSV/JSONL/JSON 文件运行：

```bash
python3 -m cross_lag_audit scan \
  --left logs.csv \
  --right metrics.csv \
  --lag-min -20 \
  --lag-max 20 \
  --tick-seconds 1 \
  --output report.json
```

从标准输入读取任务 JSON：

```bash
cat job.json | python3 -m cross_lag_audit scan --backend python
```

CSV 自动识别 `time/timestamp/ts/时间/时间戳` 和 `value/metric/count/值/数值` 等表头。空输入和常量列是有效审计结果，CLI 返回 0，并在 JSON 中给出明确状态。输入文件、JSON 或参数错误返回 2，并输出 `input_error` JSON。

## 输出字段

`LagScanReport.to_dict()` 的主要字段如下。

| 字段 | 含义 |
| --- | --- |
| `schema` | `cross-lag-audit-result/v1` |
| `status` | `ok`、`empty_input`、`no_overlap`、`constant_columns` 或 `insufficient_evidence` |
| `time_mode` | `timestamp` 或 `sample_index` |
| `lag_unit` | `common_tick` 或 `sample_index` |
| `tick_seconds` | 公共刻度物理长度 |
| `lag_min` / `lag_max` | 实际扫描的闭区间 |
| `lags[].lag` | 整数滞后 |
| `lags[].lag_seconds` | 时间模式下的物理滞后 |
| `lags[].coefficient` | 当前滞后的 Pearson 系数，不可计算时为 `null` |
| `lags[].effective_overlap_count` | 当前滞后真实进入累加的配对数 |
| `lags[].matched_time_point_count` | 当前滞后匹配到的不同时间身份数 |
| `lags[].state` | 配对数和方差状态 |
| `lags[].confidence_status` | `high/medium/low/unavailable` |
| `lags[].confidence` | p 值、t 统计量、自由度、Fisher 区间和分数 |
| `lags[].sample_range` | 左右流的规范索引范围、tick 范围和秒范围 |
| `best_lag` / `best_coefficient` | 确定性选择的最佳滞后 |
| `best_selection` | 选择规则、等价组大小和平局状态 |
| `summary.total_aligned_pairs` | 所有滞后有效配对数之和 |
| `verification` | 时间身份核验次数、重复时间点、尺度中位数增量、无效值和后端 |

## 性能与状态

热核为每个活跃滞后维护一个 Welford 累加器和一组范围计数器，状态规模是 `O(L)`，其中 `L` 是扫描滞后数。实现不构造 `N × L` 配对矩阵，也不保存每个滞后的全部配对。

本次交付环境为 Ubuntu 24.04、Python 3.12.3、g++ 13.3.0、16 逻辑 CPU，验收时同机还有其他并发任务。默认基准使用左流 246,316 个 1 秒采样、右流 61,539 个 4 秒采样，扫描 `-32..32` 共 65 个滞后，每轮处理 4,000,035 个对齐对。最近一次 5 轮结果为：

- 中位数吞吐：`2,954,067` 对齐对/秒
- 最低轮次：`2,497,167` 对齐对/秒
- 门禁：`2,000,000` 对齐对/秒
- 每轮最佳滞后均为 `12`，系数为 `1.0`

详细机器结果见 [reports/benchmark-report.json](reports/benchmark-report.json) 和 [reports/acceptance-report.json](reports/acceptance-report.json)。绝对速率会随共享主机负载变化，C++ 热核本身有更大余量。

## 验证证据

- 11 个 `unittest` 用例全部通过，覆盖手算滞后方向、时间尺度、空序列、单点、常量列、重复时间点、不同长度、长滞后边界、缩放不变、记录置换、分片乱序合并和 CLI。
- `acceptance.py` 额外执行 120 组确定性随机矩阵，对原生 C++、纯 Python 和 80 位 Decimal/Fraction 参考逐滞后比较系数、配对数、状态和范围。
- 分片验收将同一时间尺度负载切成 3 个分片并按 `[2, 0, 1]` 顺序提交，最终报告与整批报告的 `lags` 完全相等。
- 一键日志位于 `artifacts/run-acceptance.log`，单元测试日志位于 `artifacts/unittest.log`。

## 项目结构

```text
cross_lag_audit/
  __init__.py        # 公共 API
  cli.py             # JSON/JSONL/CSV CLI
  scanner.py         # scan_lags 与 LagScanSession
  prepare.py         # 输入提取、身份排序和重复点处理
  times.py           # Decimal 时间解析与公共 tick 推断
  engine.py          # Python Welford 内核与后端调度
  native.py          # C++ 共享库 ctypes 加载和构建
  confidence.py      # t 检验、Fisher 区间和置信等级
  selection.py       # 确定性最佳滞后选择
  reference.py       # Fraction/Decimal 高精度参考
  report.py          # JSON 安全报告对象
  benchmark.py       # 性能契约负载和报告
cpp/lag_scan_core.cpp  # C++17 热核
tests/test_cross_lag.py
acceptance.py
benchmark.py
run_acceptance.sh
examples/
reports/
```

## 实现选择说明

题目没有指定唯一的置信阈值、重复时间点配对策略和平局规则。本工程把这些策略全部显式输出并文档化，统计核心仍使用标准 Pearson 口径。默认时间对齐要求时间戳落在公共 tick 网格上，不做插值，因为插值会引入额外数值并改变有效样本身份。
