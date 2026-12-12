# Spatial Audit

零第三方依赖的网格空间自相关审计工具。它合并乱序分片，对真实的唯一邻接关系计算全局 Moran’s I，核验边界与方向，并输出题面要求的五个核心字段。

## 快速运行

```bash
python3 tests/run_tests.py
python3 -m spatial_audit audit examples/rook_2x2.json
python3 -m spatial_audit audit examples/sharded_grid_3x4.json --output /tmp/report.json
python3 benchmarks/bench_throughput.py
```

也可以安装命令行入口：

```bash
python3 -m pip install -e .
spatial-audit audit examples/sharded_grid_3x4.json
```

包只使用 Python 标准库，要求 Python 3.10+。

## 输入契约

单个 JSON 对象可以包含整张网格，也可以用 `shards` 给出多个分片。JSONL 文件的每一行是一个分片对象；目录中的 `.json`、`.jsonl` 文件按文件名排序后作为同一批分片合并。直接审计一个本身包含 `shards` 的完整载荷时，把该 JSON 文件作为输入即可。

```json
{
  "weights_id": "rook-3x4-sharded",
  "cells": [
    {"id": "r0c0", "row": 0, "col": 0, "value": 1.2},
    {"id": "r0c1", "row": 0, "col": 1, "value": null}
  ],
  "adjacency": [
    {"source": "r0c0", "target": "r0c1", "weight": 1.0}
  ],
  "shards": [
    {
      "shard_id": "L",
      "cells": [],
      "adjacency": [
        {"source": "r0c1", "target": "r0c2", "boundary": true, "shard_id": "L"}
      ]
    }
  ]
}
```

字段兼容常见别名，例如 `cell_id/cellId`、`r/y`、`c/x`、`v/z`、`src/from`、`dst/to`、`w/coefficient`。

### 合并规则

- 单元格按全局 `id` 合并。重复出现的同一格只计一次；同一 ID 的坐标或有效数值冲突会抛出 `ContractError`。
- `value: null`、显式 `missing: true`、`valid: false`、`observed: false` 或非有限值都属于缺失/无效格。缺失格不会被补成零，也不进入 Moran 均值、方差和乘积。
- 邻接关系按真实端点身份去重。相同有向关系的重复记录只保留一个权重；同一物理边在多个分片中反向出现时仍归为同一条物理边。
- 没有显式方向的规范网格边按无向物理对处理，计算时包含两个矩阵方向。显式 `orientation: "directed"`、`directed: true` 或同一对端点存在不同反向权重时，保留精确有向权重，不做对称化。
- 坐标只用于核验已有邻接和统计边界。程序不会根据 `row/col` 或格号自动补建输入中不存在的邻居。

### 边界计数

默认 `boundary_scope: "auto"`：

- 若批次中存在 `boundary`、`is_boundary`、`cross_shard`、跨分片重复边等边界意图，`boundary_edge_count` 统计去重并通过核验的声明/分片边界边。
- 若没有边界声明，但单元格带有坐标，则统计坐标包络外围上的轴相邻边，即位于最小/最大行或列且沿外围相邻的唯一边。
- `boundary.outer_perimeter_edge_count`、`declared_boundary_edge_count`、`cross_shard_boundary_edge_count`、原始边界记录数和重复边界记录数会同时保留在报告中。
- 坐标距离不是单位邻接、方向标签与坐标方向不一致或端点无法解析时，会写入 `boundary.mismatches` 或 `direction_mismatches`，并把 `boundary.verification_status` 标为 `mismatch`。

CLI 可用 `--boundary-scope declared|outer_perimeter|all` 覆盖自动策略，用 `--include-boundary-edges` 输出逐条核验结果，用 `--strict` 在核验矛盾时返回退出码 3。

## 输出字段

核心结果同时提供英文和中文字段：

| 字段 | 含义 |
| --- | --- |
| `morans_i` / `自相关值` | 合并后有效格诱导子图上的全局 Moran’s I；退化情形为 `null` |
| `adjacency_weight_identity` / `邻接权重身份` | 输入的 `weights_id`，缺失时使用实际权重矩阵的稳定指纹 |
| `boundary_edge_count` / `边界边数` | 按当前边界策略去重后的边界边数 |
| `valid_cell_count` / `有效格数` | 有限且非缺失的唯一单元格数 |
| `significance_status` / `显著性状态` | `empty_grid`、`single_cell`、`constant_values`、`missing_only`、`no_valid_adjacency`、`not_significant`、`significant_positive`、`significant_negative` 等 |

报告还包含 `counts`、`adjacency_weights`、`boundary`、`moran`、`significance`、`data_quality` 和运行选项。

Moran’s I 使用标准公式：

```text
I = n / S0 * Σij w_ij (x_i - x̄)(x_j - x̄) / Σi (x_i - x̄)^2
```

数值求和使用 `math.fsum` 降低顺序误差。显著性默认对小样本（`n <= 8`）做确定性全排列，对大样本使用空间随机化解析矩、z 分数和双侧正态 p 值；也可用 `--significance-method analytic` 强制解析路径。常量网格、单点、空网格和无有效邻接不伪造系数或显著性。

## Python API

```python
from spatial_audit import AuditOptions, SpatialAuditor, audit_payload

report = audit_payload({
    "weights_id": "example",
    "cells": [{"id": "a", "value": 1}, {"id": "b", "value": 2}],
    "adjacency": [{"source": "a", "target": "b"}],
})

auditor = SpatialAuditor(AuditOptions())
auditor.add_shard(shard_one)
auditor.add_shard(shard_two)
merged_report = auditor.report()
```

批处理入口会自动选择规范网格紧凑内核、通用分片/别名台账或有向权重台账。流式对象的内部状态只随唯一格和唯一边增长，不保留全部原始重复记录。

## 验证与性能

- `tests/run_tests.py`：14 项 unittest，覆盖空网格、单点、常量、缺失格、分数值、非对称有向权重、2×2 棋盘、乱序分片、重复边界、流式合并、随机网格与 `Fraction` 高精度参考对拍、坐标不补邻接、方向矛盾和 CLI JSON 输出。
- `tests/reference.py`：独立的 `Fraction` 朴素参考实现，不复用生产求和代码。
- `benchmarks/bench_throughput.py`：构造 708×708 网格，包含 501,264 个格和 1,001,112 条物理邻接关系；计时包含归一化、去重、边界/方向核验、Moran 和显著性，而不是只测输入摄入。
- 最近一次七轮报告见 [verification/benchmark-report.json](verification/benchmark-report.json)，最慢一轮约 629,056 关系/秒，中位约 667,771 关系/秒。门禁为每轮最慢速度不低于 500,000 邻接关系/秒。

## 目录

```text
spatial_audit/       包入口、契约、台账、边界、Moran、显著性、快路径和 CLI
tests/               unittest 与独立高精度参考
benchmarks/          完整流水线吞吐脚本
examples/            可复现样例及其生成器和报告
verification/        测试日志和性能报告
```
