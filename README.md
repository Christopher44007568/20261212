# Matrix Inverse Square Root Transform

从空项目交付的对称矩阵逆平方根训练变换。核心计算为

```text
Y = A^(-1/2),  A symmetric
residual = Y A Y - I
gradient = dL/dA
```

实现同时提供纯 Python/NumPy 路径、可选 C++ Jacobi 原生路径、100 位
`mpmath` 病态修正路径，以及幂等的绝对行分块装配器。

## 快速使用

```python
import numpy as np
from minv_sqrt import matrix_inverse_sqrt

a = np.array([[4.0, 1.0], [1.0, 3.0]])
upstream = np.ones_like(a)          # dL/dY；省略时等价于 dL/dY = Y
result = matrix_inverse_sqrt(a, upstream=upstream)

result.transform.data               # Y，严格对称
float(result.reconstruction_error)  # max |Y A Y - I|
result.gradient.data                # dL/dA，严格对称
result.eigen_state.values           # 升序特征值
result.eigen_state.vectors.data     # 特征向量列
result.status, result.domain_state  # 状态与域诊断
```

`result.transform`、`result.gradient` 是带 `.data` 的数组代理，也支持
`np.asarray(...)`、索引和常见矩阵运算。`reconstruction_error` 是
`float` 子类，可直接比较，也带 `.max_abs`、`.fro`、`.relative_fro`。

兼容导入：

```python
from misqrt import matrix_inverse_sqrt, MatrixInverseSqrt
from minv_sqrt import inverse_sqrt, misqrt, TransformResult
```

## 反向梯度

给定上游梯度 `U = dL/dY`，对对称输入 `A` 使用完整的 Frechet 导数：

```text
A = Q diag(lambda) Q^T
F_ij = (f(lambda_i) - f(lambda_j)) / (lambda_i - lambda_j), i != j
F_ii = f'(lambda_i),  f(lambda) = lambda^(-1/2)
gradient = Q [ sym(Q^T U Q) .* F ] Q^T
```

未提供 `U` 时使用 `U = Y`，即目标 `0.5 * ||Y||_F^2`，其梯度为
`-0.5 * A^(-2)`。所有路径返回的梯度都会再次对称化。

## 非正定策略

| 策略 | 行为 |
|---|---|
| `strict` / `report` | 不截断任何正特征值；非正定返回 `ok=False`、域状态和 NaN 变换 |
| `raise` / `error` | 非正定直接抛 `NonPositiveDefiniteError` |
| `clamp` / `regularize` | 只对非正方向使用按谱尺度计算的 floor |
| `pseudo` | PSD 零方向贡献为 0；负方向仍视为非法 |

**没有任何固定正特征值阈值。** 条件数达到 `1e8` 或残差超过
`5e-9` 的小矩阵自动切换到 100 位谱分解；正常矩阵保持快速双精度路径。

## 分块装配

```python
from minv_sqrt import BlockAssembler

assembler = BlockAssembler(size=n, generation="g1")
assembler.add_block(a[0:23], start=0, stop=23, block_id="node-a")
assembler.add_block(a[23:], start=23, stop=n, block_id="node-b")
assembler.add_empty("empty-tail-guard", n, n)
result = assembler.finalize()
```

保证：

- 块按绝对规范行坐标装配，投递顺序和块数不影响结果。
- 同一 `block_id` 的重复投递幂等；相同行内容的不同块 ID 也幂等。
- 相同行位置出现不同内容立即抛 `BlockConflictError`，不会覆盖。
- 零行数组和显式空块都保留在 `empty_chunks_retained`。
- 尾块必须覆盖全部行，否则 `finalize()` 抛 `MissingTailError`。
- 新 `generation` 在首个新块到达时强制清空旧块状态。
- `matrix_identity` 只由规范对称矩阵内容决定，与分块数、块顺序和空块无关。

引擎也可直接作为流使用：

```python
engine = MatrixInverseSqrt()
engine.begin(n)
engine.add_block(a[0:23], start=0, stop=23)
engine.add_block(a[23:], start=23, stop=n)
result = engine.finalize()
```

## 原生路径与资源

```bash
make native
python -m minv_sqrt.benchmark --runs 5 --check
```

C ABI 为：

```c
int misqrt_transform(
    const double *a, int n, int policy, int symmetrize,
    int compute_gradient, const double *upstream,
    double *transform, double *gradient, double *eigenvalues,
    MisqrtStats *stats);
```

原生 Jacobi 路径使用 `n*n` 双精度工作区，外加 `O(n)` 特征值空间，因此
几何工作区比约为 `1.0`；当前 160 阶验收实测为 `1.00625`，低于 `1.5`。
原生残差超过阈值或条件数过大时自动回退高精度路径。

当前机器验收结果：

| 指标 | 结果 | 门限 |
|---|---:|---:|
| 1e12 条件数变换误差 | `0.0`（浮点输出舍入级） | `< 1e-6` |
| 1e12 条件数梯度误差 | `~2e-16` | `< 1e-6` |
| 极端尺度 `1e-100 / 1e100` 误差 | `3.5e-16 / 4.7e-66` | `< 1e-6` |
| 原生中位吞吐 | `~30 万元素/秒` | `>= 20 万` |
| 最大工作区比 | `1.00625` | `< 1.5` |
| 输出对称误差 | `0.0` | 必须 |

## 验证

```bash
bash run_tests.sh
bash run_acceptance.sh
```

`run_acceptance.sh` 执行 pytest、100 位差分、近奇异、极端尺度、策略、
分块身份、重复和缺尾失败模式，以及原生吞吐/内存门限，并写出：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`
