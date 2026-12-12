# 类别分片 ArcFace

从空仓库交付的精确类别分片 ArcFace 训练项。每个类别片只保存自己的分类权重，
但损失、全局 softmax 分母和反向梯度始终按完整词表计算。缺少尾部类别片时默认
直接拒绝，不会悄悄把局部 softmax 当成全局监督。

核心输出：

- 每个样本的目标夹角 `target_angles`、目标余弦 `target_cosines`；
- 加角间隔后的目标余弦与 logit、逐样本损失和 reduction 后损失；
- 全局类别样本计数 `class_counts` 与每片类别计数 `shard_class_counts`；
- 对原始 embedding、原始分类权重的反向梯度；
- 每片权重梯度、目标余弦梯度、覆盖证明、checksum 和成本统计。

热路径是随源码构建的 C11 + OpenMP 核；没有编译器或设置
`ARCFACE_NO_NATIVE=1` 时自动使用同语义的纯 Python 全词表回退。运行时不依赖
NumPy、PyTorch 或其他第三方包。

## 数学口径

对样本 `i`、类别 `j`，先做 float64 的 L2 归一化：

```text
z_ij = <x_i, w_j> / (||x_i|| ||w_j||)
theta_ij = acos(clamp(z_ij, -1+eps, 1-eps))
logit_ij = scale * z_ij                         (j != y_i)
logit_iy = scale * cos(theta_iy + margin)       (j == y_i)
loss_i = logsumexp_j(logit_ij) - logit_iy
```

目标类也保留在分母中。margin 对目标余弦的几何导数为
`sin(theta+margin)/sin(theta)`；反向再乘 ArcFace 的 `scale`，最后按
`reduction="mean"` 除以批大小。embedding 与权重的 L2 归一化 Jacobian 均被计入，
因此梯度对应调用者传入的原始向量，而不是仅对归一化向量求导。

默认 `scale=64.0`、`margin=0.5`、`eps=1e-15`、`normalize=True`、
`reduction="mean"`。也支持 `reduction="sum"`、`"none"` 与 `easy_margin=True`。

## 快速开始

```python
import array
import arcface_shard as af

dim = 8
weights = array.array("d", ...)          # 全局类别权重，按 class id 排列
embeddings = array.array("d", ...)       # 批样本
labels = [0, 3, 7]

shards = [
    af.ClassShard((0, 1, 2), weights[0:3 * dim], shard_id="node-0"),
    af.ClassShard((3, 4, 5), weights[3 * dim:6 * dim], shard_id="node-1"),
    af.ClassShard((6, 7), weights[6 * dim:8 * dim], shard_id="node-2"),
    af.ClassShard((), array.array("d"), shard_id="empty-but-valid"),
]

# num_classes 是完整性声明，必须显式给出，才能发现缺失的尾部类别。
bank = af.restore_shards(shards, num_classes=8, dim=dim)
trainer = af.ArcFaceTrainer(bank=bank, threads=4)
result = trainer(embeddings, labels)

print(result.loss)
print(result.target_angles)
print(result.target_cosines)
print(result.class_counts)
print(result.grad_embeddings)
print(result.grad_weights)
print(result.coverage.checksum)
```

一次性调用同义接口：

```python
result = af.sharded_arcface(
    embeddings,
    labels,
    shards,
    num_classes=8,
    dim=dim,
    config=af.ArcFaceConfig(scale=64.0, margin=0.5),
    threads=4,
)
```

别名：`arcface_sharded_loss`、`sharded_arcface_forward_backward`、
`arcface_forward_backward`。

## 分片与恢复

`ClassShard.class_ids[k]` 是本地第 `k` 行权重的全局类别身份。恢复时：

- 任意 shard 到达顺序、任意 shard 内行顺序都会被规范排序；
- 空 shard 合法，但不进入分母；
- 全局 class id 必须唯一，缺失或重复默认抛错；
- `num_classes` 固定了声明词表，即使恢复输入中看不到尾部片也能检测缺类；
- checksum 由全局 class id 与原始权重行按 class id 规范顺序计算，shard 换序不改变它；
- 权重梯度始终写回原始 shard 行，并同时提供按全局 class id 排列的 `grad_weights`。

快照往返：

```python
snapshot = bank.to_snapshot()
restored = af.ClassBank.from_snapshot(snapshot)
```

显式允许不完整词表时：

```python
result = af.sharded_arcface(
    embeddings, labels, shards,
    num_classes=C, dim=dim, allow_incomplete=True,
)
assert not result.coverage.complete
assert not result.stats.speed_target_valid
assert not result.stats.memory_target_valid
```

此时目标类若不在已提供分片中会抛 `MissingTargetClassError`；部分分母只能用于
诊断，不能作为有效训练目标。

## 独立高精度参考

`full_vocab_reference` 是整词表、纯 Python 的独立实现，默认 float64，也可切换到
70 位以上 Decimal 三角函数与指数：

```python
reference = af.full_vocab_reference(
    embeddings, labels, weights,
    num_classes=C, dim=dim,
    high_precision=True, precision=80,
)
```

本仓库验收使用该参考核对目标角、余弦、margin 余弦、逐样本损失、embedding
梯度和权重梯度。

## 边界语义

- **空类别**：类别权重仍参与全局分母；`class_counts[j] == 0`。
- **单类批**：同一标签重复时正常计算，权重梯度在重复样本上累加。
- **单类词表**：softmax 目标概率恒为 1，损失和目标梯度为 0。
- **空批**：损失为 0，输出梯度为零，类别计数全零。
- **重复样本**：逐样本 embedding 梯度独立，权重梯度求和。
- **极端夹角**：余弦钳制到 `[-1+eps, 1-eps]`，避免 `acos` 奇点与非有限值。
- **尾类零样本**：尾类仍进入 loss 分母；不会因批内没有样本而丢失。
- **恢复后换序**：数值与全局梯度身份不随 shard 输入顺序改变。
- **零范数/NaN/Inf**：抛 `ZeroNormError` 或 `NonFiniteInputError`。

## 性能与内存口径

分片路径按 shard 计算局部类别块，使用一个最多 `batch/16` 行的 logits tile 完成
稳定全局 logsumexp 和反向，避免物化 full logits。每次 `train_step` 都重新扫描
全部 class id 做完整性核验，核验时间计入总耗时。

本机 20 核、`C=4096, D=64, N=128, 8 shards` 的代表性结果：

- 单线程整词表基线约 `4.31e3` 样本/秒；
- 8 线程类别分片约 `1.22e4` 样本/秒，约 `2.82x`（多次运行约 `2.1–2.8x`）；
- 附加空间 `281088 / 4194304 = 6.70%`，低于 25%；
- Decimal 70 位参考最大绝对误差约 `1.78e-14`，低于 `1e-6`。

一键验证：

```bash
./run_tests.sh
./run_acceptance.sh
python3 benchmark.py --strict
python3 -m arcface_shard demo
```

验收产物写入 `artifacts/`。缺尾片时严格模式会拒绝；`allow_incomplete=True`
会明确把速度与内存目标标为无效。
