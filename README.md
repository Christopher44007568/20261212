# 距离相关旋转不变审计组件

`dcor-audit` 从空仓库交付一个可独立运行的距离相关（distance correlation）组件。规范路径使用 Euclidean L2 距离、双中心化和标准有偏总体距离相关定义；C++17 流式核负责高性能计算，Python `decimal` 80 位参考实现负责小样本差分验收。

组件对坐标正交旋转、公共正缩放、配对样本行置换和任意乱序分片保持同一全局结果。X 与 Y 的特征维度可以不同；每个分片的维度身份必须一致，不同维度的分片会在合并边界被拒绝，并给出首个不一致样本。

## 一键验证

```bash
bash run_acceptance.sh
```

该脚本会编译 C++ 核、运行 11 个 `unittest` 用例、执行 32 项端到端验收、运行性能门禁并生成示例输出。主要证据文件为：

- [reports/acceptance-report.json](reports/acceptance-report.json)：32 项端到端检查快照。
- [reports/benchmark-report.json](reports/benchmark-report.json)：性能与工作集报告。
- [reports/external-dcor-crosscheck.json](reports/external-dcor-crosscheck.json)：与临时安装的 `dcor 0.7` 的第三方对拍。
- [reports/run-acceptance.log](reports/run-acceptance.log)：完整一键脚本日志。
- `artifacts/` 中保留同次运行的 JSON 报告和 CLI 冒烟产物。

也可以分开运行：

```bash
bash scripts/build_native.sh
bash scripts/run_tests.sh
python3 acceptance.py
python3 benchmark.py --check --json-out artifacts/benchmark-report.json
```

核心包只依赖 Python 标准库和随仓库构建的 C++ 共享库。若没有 C++ 编译器，`backend="python"` 会使用纯 Python/Kahan 路径；高精度参考使用标准库 `decimal`，不需要 NumPy、SciPy 或 pytest。当前验证环境为 Ubuntu 24.04、Python 3.12.3、g++ 13.3.0、16 个逻辑 CPU，验收时同机还有其他并发评测任务。

## Python API

```python
from dcor_audit import compute_distance_correlation, reference_distance_correlation

X = [[-1.0, 1.0], [-0.5, 0.25], [0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]
Y = [[1.0], [0.25], [0.0], [0.25], [1.0]]

result = compute_distance_correlation(X, Y, threads=1)
print(result.distance_correlation)
print(result.to_dict())

reference = reference_distance_correlation(X, Y)
```

输入是“样本行 × 特征列”的两个矩阵。`X` 的维度 `p` 和 `Y` 的维度 `q` 不需要相等。行顺序不影响结果，因为所有样本对和双中心化矩阵都随同一置换同步重排。

### 分片与乱序合并

```python
from dcor_audit import DistanceCorrelationAuditor

auditor = DistanceCorrelationAuditor(threads=1)
auditor.add_shard({
    "shard_id": "head",
    "x": X[:3],
    "y": Y[:3],
    "sample_ids": ["s0", "s1", "s2"],
})
auditor.add_shard({
    "shard_id": "tail",
    "x": X[3:],
    "y": Y[3:],
    "sample_ids": ["s3", "s4"],
})
report = auditor.finish()
```

分片可以按任意顺序提交，空分片和只有一个样本的尾部分片都会保留在分片收据中。所有样本最终进入同一个全局距离相关计算；不会把各分片的局部相关系数直接平均。若两个非空分片的 `x_dimension/y_dimension` 身份不同，会抛出 `DimensionMismatchError`，其 `first_inconsistent_sample` 包含分片号、原因和两侧维度身份。

## JSON 输出契约

`compute_distance_correlation(...).to_dict()` 或 CLI `compute` 输出包含：

```json
{
  "schema": "dcor-audit-result/v1",
  "distance_correlation": 0.6767762497638838,
  "distance_correlation_squared": 0.457815...,
  "valid_sample_count": 32,
  "zero_dependence": false,
  "dependence_state": "dependent",
  "estimable": true,
  "status": "ok",
  "dimension_identity": {
    "schema": "dcor-dimension-identity/v1",
    "x_dimension": 2,
    "y_dimension": 1,
    "identity": "x2_y1",
    "coordinate_metric": "euclidean-l2"
  },
  "first_inconsistent_sample": null,
  "statistics": {
    "cross_centered_sum": 0.0,
    "x_centered_self_sum": 0.0,
    "y_centered_self_sum": 0.0,
    "ordered_pair_scans": 1024,
    "unordered_sample_pairs": 496,
    "threads": 1
  },
  "workspace": {
    "distance_matrix_allocated": false,
    "distance_matrix_slots": 0,
    "kernel_scratch_ratio_to_n_squared": 0.001959,
    "threshold_ratio": 0.25
  },
  "backend": "cpp-streaming-long-accum"
}
```

字段口径如下。

| 字段 | 含义 |
| --- | --- |
| `distance_correlation` | 标准距离相关 R，取值在 `[0, 1]`。空样本、单点和零距离方差侧返回安全数值 `0.0`，同时用 `estimable=false`、`dependence_state="not_estimable"` 和具体 `status` 标明不可估计。 |
| `distance_correlation_squared` | R²，等于 `T / sqrt(Txx * Tyy)`。 |
| `valid_sample_count` | 实际参与配对计算的样本数 `n`。 |
| `zero_dependence` | 可估计时 R 不超过 `1e-12` 为 `true`；不可估计的边界合同也报告保守的零值状态，具体原因看 `status`。 |
| `dimension_identity` | X/Y 两侧特征维度和稳定身份 `x{p}_y{q}`。 |
| `first_inconsistent_sample` | 正常计算为 `null`。输入行长度、样本数、ID 或分片维度冲突时，错误对象和 CLI 错误 JSON 给出首个不一致位置。 |
| `statistics` | 双中心化距离乘积求和、距离方差求和、扫描对数、线程数和分片合并账本。 |
| `workspace` | 明确记录没有分配 `n×n` 距离矩阵，并给出核内行和/归约缓冲相对 `n²` 个 float64 槽位的比例。 |

## 命令行

从 JSON 文件计算：

```bash
python3 -m dcor_audit compute --input examples/job.json --output artifacts/result.json
```

输入文件可以是普通成对矩阵：

```json
{
  "x": [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]],
  "y": [[0.0], [1.0], [2.0]],
  "sample_ids": ["s0", "s1", "s2"]
}
```

也可以提交乱序分片：

```json
{
  "shards": [
    {"shard_id": "b", "x": [[2.0, 3.0]], "y": [[2.0]]},
    {"shard_id": "a", "x": [[0.0, 1.0], [1.0, 2.0]], "y": [[0.0], [1.0]]}
  ]
}
```

性能基准和验收：

```bash
python3 -m dcor_audit benchmark --check --json-out artifacts/benchmark-report.json
python3 -m dcor_audit verify --report artifacts/acceptance-report.json
```

输入合同错误时 CLI 向标准输出写入 `ok=false` 的 JSON，并以退出码 2 结束；错误体包含 `first_inconsistent_sample`。

## 数学实现

对配对样本 `(X_i, Y_i)`，计算欧氏距离：

```text
a_ij = ||X_i - X_j||_2
b_ij = ||Y_i - Y_j||_2
```

距离矩阵按行和与总均值双中心化：

```text
A_ij = a_ij - rowMeanX_i - rowMeanX_j + grandMeanX
B_ij = b_ij - rowMeanY_i - rowMeanY_j + grandMeanY
```

然后使用标准有偏定义：

```text
T    = Σ_ij A_ij B_ij
T_XX = Σ_ij A_ij²
T_YY = Σ_ij B_ij²
R²   = T / sqrt(T_XX T_YY)
R    = sqrt(R²)
```

C++ 核分两遍扫描全部有序样本对。第一遍求每行距离和，第二遍在不保存距离矩阵的情况下计算中心化乘积。所有 `i,j` 都参与，最后一个样本与前面样本构成的尾部对也完整扫描。并行按样本行切分，每个线程使用独立归约变量，最后合并；默认 API 基准使用单线程以获得可复现的门禁数据。

正交旋转 `X' = X Q` 满足 `||X'_i-X'_j||_2 = ||X_i-X_j||_2`；公共缩放 `X'=sX` 使所有 X 距离乘以 `|s|`，在 R 的分子分母中抵消。验收覆盖 `1e-9` 到 `1e9` 的缩放、确定性随机正交矩阵、整体反转和随机置换。

## 验收覆盖

`acceptance.py` 和 `tests/` 覆盖：

- 空样本、单点、X/Y 维度不同。
- 全部重复向量导致一侧零距离方差，以及每个样本均匀重复后的等价性。
- 已知非线性抛物线依赖与 80 位 Decimal 参考一致。
- 随机矩阵、多种 `(n,p,q)` 组合与 Decimal 参考对拍，误差阈值 `1e-8`，实际通常为 `0` 到 `1e-15`。
- 二维随机正交旋转、多个极端公共缩放、行置换和乱序分片合并。
- 空分片、非整除分片和单样本尾部分片。
- 不同维度分片拒绝、不齐行首个错误索引、首个不一致样本诊断。
- 原生 C++ 核与纯 Python Kahan 核一致。
- CLI 成功 JSON 和错误 JSON。
- 性能门禁 `>= 300,000` 样本对/秒，工作集比例 `< 0.25`。

最近一次完整验收为 32/32 项端到端检查和 11/11 个单元测试通过。默认 `n=2048、p=16、q=8` 基准中，独立基准的 C++ 核中位约 `3.34e7` 个无序样本对/秒，端到端约 `3.08e7` 对/秒；核内行和与归约缓冲相对 `n²` 个 float64 距离矩阵字节的比例约 `0.000979`，远低于 `0.25`。与第三方 `dcor 0.7` 在随机、非线性和旋转案例上的最大绝对差为 `2.22e-15`。共享主机负载会改变绝对计时，因此报告保留每轮时间、中位数和最佳值，门禁使用中位数。

## 目录结构

```text
dcor_audit/
  core.py          # 输入规范化、结果模型、Python 回退核和 API
  reference.py      # Decimal 80 位独立高精度参考
  sharding.py      # 乱序分片账本、维度身份和全局合并
  invariants.py    # 旋转/缩放/置换和差分检查工具
  native.py        # ctypes 加载与原生库构建
  benchmark.py     # 吞吐和工作集基准
  verification.py  # 32 项端到端验收
  cli.py           # compute/benchmark/verify 命令
  native/          # 已构建的 libdcor_audit.so
cpp/dcor_core.cpp  # 流式 C++17 距离相关核
tests/             # unittest 回归和性能契约
examples/          # 最小 API 示例
scripts/           # 构建和测试脚本
acceptance.py      # 一键验收入口
benchmark.py       # 根级基准入口
distance_correlation.py
run_acceptance.sh
reports/            # 进入 Git 快照的验收、基准和第三方对拍证据
```
