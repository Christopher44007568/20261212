# 高斯混合责任度计算

从空目录实现的高斯混合 E/M 数值核心。核心用 C++20 `long double` 完成
Cholesky、对数行列式、对数域归一化、责任度和充分统计量；Python 层提供
无第三方依赖的 API、JSON CLI 和高精度 Decimal 参考实现。

## 关键保证

- **不截断责任度**：先在日志域减去每行最大对数密度，再 `exp` 归一化；
  不按阈值清零，极小正责任度会保留到 double 可表示范围。
- **极小方差稳定**：协方差通过 Cholesky 分解，`logdet` 由对角元对数求和，
  不直接计算可能下溢的行列式；默认退化协方差稳定化下界为 `1e-300`。
- **空分量不借旧统计**：每轮 E-step 的 `n/sum_x/sum_xx` 从零开始累计。
  空分量只保留 ID、先验权重、均值和协方差参数，绝不沿用上一轮统计量；
  后续恢复时，新统计只包含恢复轮次的责任度。
- **身份稳定**：分量和样本都用显式字符串 ID。分片按 shard ID 排序、样本按
  全局 sample ID 排序后归并；完全并列时按分量 ID 字典序决胜，不由 worker
  顺序或分量数组位置决定映射。
- **充分统计量**：每个分量输出 `n`、`sum_x`、`sum_xx`（行主序完整对称矩阵），
  统计量和分析用的 `mean`、`covariance` 可从输出直接核验。
- **更新轨迹**：每个 E/M 轮次记录分量 ID、当轮统计量、空/恢复状态、更新后的
  权重/均值/协方差和对数似然。

## 构建与运行

```bash
make                 # 构建 C++ 共享库和原生基准
make test            # 单元测试（含高精度、空分量、分片重排、性能契约）
make bench           # 100 万样本 × 4 分量的原生基准
make acceptance      # 独立验收并写入 verification/acceptance-report.json
```

Python 默认优先使用 `python/gmm_responsibility/libgmm_core.so`；若未构建，
会回退到纯 Python 实现。可通过 `GMM_RESPONSIBILITY_LIB` 指定共享库路径。

## Python API

```python
from gmm_responsibility import compute_responsibilities, run_em

components = [
    {"id": "wide", "weight": 0.4, "mean": [0.0], "variance": 1.0},
    {"id": "tiny", "weight": 0.6, "mean": [0.0], "variance": 1e-300},
]
samples = [
    {"id": "s0", "x": [0.0]},
    {"id": "s1", "x": [1e-150]},
]

result = compute_responsibilities(samples, components, backend="native")
print(result.responsibilities.tolist())
print([(c.id, c.stats.n, c.empty) for c in result.components])
print(result.assignment_ids)

trajectory = run_em(samples, components, iterations=4, backend="native")
print(trajectory.to_dict(include_responsibilities=False))
```

主要入口：

- `compute_responsibilities(samples, components, ...)`：单批 E-step。
- `compute_shards(shards, components, ...)`：逐分片 E-step 后按全局 ID 归并。
- `update_model(components, estep, ...)`：只使用当轮新统计量的 M-step。
- `run_em(samples, components, iterations=N, ...)`：固定轮数 E/M 轨迹。
- `run_em_shards(shards, components, iterations=N, ...)`：每轮逐分片统计后归并
  的分布式 E/M 轨迹。
- `GMMEngine`：持有当前模型的便捷门面。

分量输入支持 `covariance`（`d*d` 行主序）、`variances`（对角）或
`variance`（标量对角）。样本可以是向量、`{"id": ..., "x": ...}`，也可通过
`sample_ids=` 单独提供 ID。分片格式为 `{"id": "worker-a", "samples": [...]}`。
重复数值可正常计入，但重复的显式 sample ID 会被拒绝，避免分布式重试时
悄悄二次计权。

## 命令行

```bash
python -m gmm_responsibility examples/tiny_variance.json
python -m gmm_responsibility examples/em_trajectory.json \
    --no-responsibilities -o /tmp/trajectory.json
```

输入是包含 `components`、`samples`（或 `shards`）、可选 `iterations`、
`backend`、`empty_policy`、`covariance_floor` 的 JSON 对象。输出包含：

- `sample_ids`、`component_ids`
- `responsibilities`（或 `responsibilities_flat`）
- `assignments` 和 `assignment_ids`
- 每个分量的 `stats`、`empty`、`recovered`、`nonempty_updates`
- `log_likelihood`、`metrics`
- EM 模式下的 `steps` 和 `final_model`

## 空分量与恢复

默认 `empty_policy="freeze"`：当次 `n=0` 的分量保留原参数和原权重，但统计量
强制为零；所有分量权重随后重新归一化。`empty_policy="floor_weight"` 会先将
空分量权重抬到 `empty_weight_floor`。两种策略都不会把空分量的旧
`n/sum_x/sum_xx` 带入下一轮。

恢复状态在轨迹中以 `recovered=true` 标记。空分量在恢复轮次的
`stats.n/sum_x/sum_xx` 只来自恢复轮次数据。

## 性能与临时内存

原生基准在 Ubuntu 26.04、g++ 15、默认 `-O3` 下实测：

| 配置 | 样本-分量对 | 吞吐 |
|---|---:|---:|
| 1,000,000 样本 × 4 分量 × 1 维 | 4,000,000 | 约 7.6–7.9 M 对/秒 |
| 1,000,000 样本 × 8 分量 × 4 维 | 8,000,000 | 约 7.0 M 对/秒 |

`metrics.scratch_bytes` 只统计核内逐样本工作区（对数密度、归一化权重、
三角求解临时向量），不包含调用方输入和必须返回的 `responsibilities`。
基准中 K=4、D=1 时工作区为 144 字节，责任度输出为 32,000,000 字节，
比例约 `4.5e-6`，低于 20% 上限。

## 独立高精度验证

`gmm_responsibility.reference.decimal_responsibilities` 使用 80 位 Decimal
重新实现 Cholesky、日志密度、归一化和统计量。验收样例覆盖：

- `variance=1e-300` 的极小方差分量；
- 保留到 `1e-300` 的正责任度（未被截断）；
- 重复样本和完全并列的样本到分量映射；
- 空分量恢复后只使用新统计量；
- 32 种分片重排；映射和充分统计量保持一致；
- 原生吞吐与临时内存契约。

验收容差为 `1e-6`；当前报告中最大绝对误差低于 `1e-313`。
