# 张量列车非整除分片重构（uid5-0008）

本仓库从空目录交付一个零第三方 Python 依赖的 Tensor Train（TT，张量列车）重构组件。它把按非整除维度切开、来自多个节点且到达顺序可能混乱的核心分片，恢复为规范的 TT 核心链，并输出：

- 重构稠密张量 `result.tensor`
- 每个核心的稳定身份、规范维度序号、全局维度范围和分片范围
- 与核心同形状的逐维反向梯度 `result.gradients` / `result.dimension_gradients`
- 形状与顺序核验报告 `result.order`
- 准确性、吞吐和附加空间统计 `result.stats`

默认热路径是随源码构建的 C11 核（`tt_reconstruct/native/tt_core.c`，通过 `ctypes` 调用）；没有编译器或设置 `TT_RECON_NO_NATIVE=1` 时，自动使用同算法的纯 Python 回退。数值计算统一转换为 float64，验收另用 Decimal 60–90 位集中式参考核对。

## 一键验证

```bash
bash run_tests.sh          # 15 个 unittest 回归测试
bash run_acceptance.sh     # 重建 C 核并运行 12 项验收，写 artifacts/acceptance-report.json
python3 benchmark.py       # 1,000,000 元素端到端基准，写 artifacts/benchmark-report.json
python3 -m tt_reconstruct demo
```

最近一次本机验收结果：`12/12 PASS`；随机非整除分片对 Decimal 高精度参考的最大输出误差约 `6.7e-16`、最大梯度误差约 `5.3e-15`。100×100×100、rank `(1,6,6,1)` 的端到端（装配 + 前向 + 反向）最终中位吞吐约 `9.85e6` 元素/秒（多次复跑约 `9.4e6–1.01e7`），C 核工作区相对 8 MB 输出约 `2.9e-5`，远优于 `1e6` 元素/秒和 30% 附加空间上限。

## 快速使用

### 1. 已有规范 TT 核心

核心布局固定为 `(left_rank, mode_dimension, right_rank)`，边界秩为 1：

```python
import array
from tt_reconstruct import Tensor, reconstruct_tt

dims = (4, 7, 1, 5)
ranks = (1, 3, 2, 2, 1)
cores = [
    Tensor(array.array("d", values), shape)
    for values, shape in [
        ([...], (1, 4, 3)),
        ([...], (3, 7, 2)),
        ([...], (2, 1, 2)),
        ([...], (2, 5, 1)),
    ]
]

result = reconstruct_tt(
    cores,
    dimensions=dims,
    ranks=ranks,
    upstream_grad=None,  # None 表示 L=sum(T) 的伴随梯度；也可传入同形上游梯度
    nan_policy="isolate",
)

print(result.tensor.shape)          # (4, 7, 1, 5)
for core in result.cores:
    print(core.identity.core_id,
          core.identity.dimension_index,
          core.identity.dimension_range,
          core.identity.shape,
          core.identity.ordered_fragment_ids)

for gradient in result.gradients:
    assert gradient.tensor.shape == gradient.identity.shape

dimension_gradients = result.dimension_gradients  # {dimension_index: Tensor}
```

### 2. 非整除尾块与多节点分片

分片可以是 `ShardFragment`，也可以是等价 mapping。每个分片描述某个 TT 核心中间轴上的连续区间 `[start, end)`：

```python
from tt_reconstruct import (
    ShardFragment,
    contiguous_ranges,
    reconstruct_train_tensor,
    slice_core_into_fragments,
)

ranges = contiguous_ranges(7, chunk_size=3)
# [(0, 3), (3, 6), (6, 7)]，最后一块是非整除尾块
fragments = slice_core_into_fragments(
    core_for_dimension_1,
    ranges,
    core_id="train-core-1",
    dimension_index=1,
    node_ids=["node-a", "node-b", "node-c"],
)

# 真实输入可任意打乱 fragments / nodes 顺序；实现按全局区间恢复顺序。
result = reconstruct_train_tensor(
    fragments,
    dimensions=(4, 7, 1, 5),
    ranks=(1, 3, 2, 2, 1),
)
```

多节点输入也可直接传 `nodes=[{"node_id": "n0", "fragments": [...]}, ...]`。若只有部分维度被切分，可把其余完整核心作为 `cores=` / `base_cores=` 传入，分片结果会按 `dimension_index` 替换对应核心。

## 分片身份与顺序契约

- 规范顺序永远由 `dimension_index` 和全局区间决定，不使用输入列表顺序、节点编号或分片到达顺序。
- 每个核心必须覆盖 `[0, dimension)`：首片从 0 开始，后续区间首尾相接，最后一片结束于全局维度长度。
- 重叠、缺口、越界、同一维度映射到多个核心都会抛出 `ShardOrderError` 或 `CoreIdentityError`，不会静默拼接。
- 零长度分片仍保留在 `CoreIdentity.ordered_fragment_ids`、`shard_ranges` 和 `OrderReport.coverage` 中；不会因为不贡献字节而被删除。
- 全局维度为 0 时仍返回该核心及其 `(rank_left, 0, rank_right)` 梯度形状，`dimension_range=(0, 0)`。
- 维度长度为 1 时形状中的 `1` 永不被 squeeze；坐标索引仍为 0，并记录在 `OrderReport.singleton_dimensions`。
- 声明的 `core_id`/`dimension_index` 若与实际区间和形状冲突，组件以全局 `dimensions`、区间长度和 rank 契约做身份恢复，并在 `identity.notes` / `identity_remapped` 中留痕。
- 梯度与核心使用同一个 `CoreIdentity` 对象映射，返回顺序与规范核心顺序一致，避免核心身份和梯度形状互换。

## 数学与梯度

对核心 `C_k ∈ R^{r_{k-1}×d_k×r_k}`，重构张量为：

```text
T[i_0,...,i_{m-1}] =
  Σ_{a_1,...,a_{m-1}}
  C_0[0,i_0,a_1]
  C_1[a_1,i_1,a_2]
  ...
  C_{m-1}[a_{m-1},i_{m-1},0]
```

前向对每个输出元素按选中的模式切片做矩阵向量链乘，只保存当前 bond vector。反向对同一输出元素保存左侧 bond 向量，并从上游梯度开始反向传播右侧伴随向量；对每个核心条目累计：

```text
dL/dC_k[a,i_k,b] += upstream[i] * F_k[a] * Q_{k+1}[b]
```

因此梯度形状严格等于对应核心形状。默认 `upstream_grad=None` 等价于 `L=Σ T`（上游全 1）；训练场景应传入损失对重构张量的上游梯度。测试同时用 Decimal 高精度参考和中心有限差分核对梯度。

## 非数与异常值策略

- `nan_policy="isolate"`（默认）：扫描并报告每个核心的 `nan_count`、`inf_count`、`max_abs` 和首个坏位置； contraction 时把非有限系数按 0 隔离。坏核心身份、区间、顺序和形状照常输出，其他核心的结果与梯度保持有限。
- `nan_policy="propagate"`：使用 IEEE 浮点语义，NaN/Inf 按集中式参考自然传播，用于数值一致性复现。
- `nan_policy="strict"`：发现任何非有限核心立即抛出 `NonFiniteCoreError`。
- 有限但幅值很大的输入不做截断或归一化；C 核使用 float64 累加，验收中 `1e9` 量级核心产生约 `1e27` 输出时，相对高精度参考误差约 `2e-16`。

## 性能与空间

热核没有物化 `m × output` 的前缀/后缀张量。单次前向/反向的常驻工作区只有 bond vector 和坐标数组，统计在 `result.stats["native_scratch_bytes"]` / `auxiliary_bytes`。返回的重构张量、核心和梯度是要求交付的数据，不计入算法临时工作区。

基准命令默认构造 100×100×100、rank `(1,6,6,1)`、7 个非整除 worker 分片并打乱顺序，计时包含分片装配、C 前向和 C 反向。当前机器结果见 `artifacts/benchmark-report.json` 与 `artifacts/acceptance-report.json`。若目标机器较慢，可运行：

```bash
python3 benchmark.py --dims 100,100,100 --ranks 1,4,4,1 --runs 5
```

## 主要 API

- `reconstruct_train_tensor(input_data, cores=None, fragments=None, nodes=None, dimensions=None, ranks=None, upstream_grad=None, ...)`：统一入口。
- `reconstruct_tt(cores, dimensions, ranks, upstream_grad=None, ...)`：规范稠密核心。
- `reconstruct_sharded(fragments=..., nodes=..., dimensions=..., ranks=..., base_cores=None, ...)`：先装配分片再重构。
- `assemble_sharded_cores(fragments, dimensions, ranks, ...)`：只做身份恢复、区间校验和沿模式轴拼接，返回 `(list[AssembledCore], OrderReport)`。
- `contiguous_ranges(dimension, workers=..., chunk_size=...)`：生成非整除连续区间和短尾块。
- `slice_core_into_fragments(core, ranges, core_id=..., dimension_index=..., node_ids=...)`：测试/数据生成辅助。
- `Tensor`：紧凑 float64 容器，支持嵌套列表、`array.array`、缓冲协议和可选 NumPy 数组转换；`.to_list()` / `.to_numpy()` 可导出。

`ReconstructionResult.summary()` 返回可 JSON 化的身份、形状、有限性和性能摘要；`to_jsonable(include_data=True)` 可附带全部数据。

## 目录

```text
tt_reconstruct/
  tensor.py       # float64 Tensor 与 array-like 适配
  errors.py       # 顺序、身份、梯度、非数错误
  model.py        # CoreIdentity / OrderReport / ReconstructionResult
  sharding.py     # 分片适配、非整除规划、校验、拼接、身份恢复
  reference.py     # 纯 Python 参考、反向和 Decimal 高精度参考
  native.py       # C11 核 ctypes 绑定与按需编译
  engine.py       # 统一编排和梯度结果
  native/tt_core.c
tests/test_tt_reconstruct.py
acceptance.py     # 12 项端到端验收
benchmark.py      # 吞吐/空间/一致性基准
run_tests.sh
run_acceptance.sh
pyproject.toml
artifacts/        # 测试、验收和基准报告
```

## 设计取舍

形状与顺序核验被视为准确性的必要成本，因此每次装配都会检查区间覆盖、秩契约和规范排序；这些检查只遍历分片元数据与核心参数，不扫描额外输出张量。错误输入采用显式异常而不是“平均结果正常即可”的静默降级。性能由 C 热核和流式 bond contraction 保证，正确性由独立 Decimal 参考、有限差分和 15 个回归测试固定。

Repository initialized for 20261212.
