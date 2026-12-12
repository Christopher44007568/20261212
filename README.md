# 逐图隔离的软 Dice 分割损失

这个仓库从空目录交付一个零外部服务的 Python 分割损失组件。核心约束是：**一张图的 Dice 分母只能来自这张图**。即使同批另一张图只剩一个前景像素，也不会把邻近图片的预测和或掩膜和混入它的分母。

每个结果同时返回：

- 逐图损失 `losses`
- 与预测同形状的空间梯度 `gradients`
- 逐图有效像素数 `valid_pixels`
- 逐图、独立的分母状态 `denominator_status`
- 分母、分子、预测和、目标和、交集、稳定图片 ID

## 一键验证

```bash
bash run_tests.sh       # 40 个回归测试
bash run_acceptance.sh  # 6 项端到端验收，写 artifacts/*.json
```

最近一次验收结果：`6/6 PASS`。高精度 Decimal 基准的最大损失差 `1.11e-16`、最大梯度差 `5.55e-17`；2048 张图、每图 256 个像素的批量路径相对逐图路径的吞吐比为 `8.5x` 以上，临时工作区为输入的 `6.25%`。

## 计算口径

对第 `i` 张图，且只在有效像素集合 `V_i` 上：

```text
I_i = sum(p * t)
P_i = sum(p)
T_i = sum(t)
D_i = P_i + T_i
loss_i = 1 - (2 * I_i + smooth) / (D_i + smooth)
```

所有 `I_i`、`P_i`、`T_i`、`D_i` 都按图片独立归约。默认 `empty_target_policy="zero"` 时，`T_i == 0` 的图片返回零损失和零梯度；若选择 `"smooth"`，则仍只使用这张图自己的 `P_i` 和 `T_i` 计算平滑 Dice。

对概率 `p` 的空间梯度为：

```text
d loss / d p = (2 * I + smooth) / (D + smooth)^2
               - 2 * t / (D + smooth)
```

`from_logits=True` 时先计算 `p = sigmoid(logit)`，再乘以 `p * (1 - p)` 返回对 logit 的空间梯度。`valid=False` 和 `ignore_index` 指定的像素梯度恒为 0。

## 分母与空掩膜

| 状态 | 条件 | 默认损失/梯度 |
| --- | --- | --- |
| `per_image_nonempty` | `T_i > 0` 且 `D_i + smooth > 0` | 正常 Dice |
| `per_image_empty_target` | `T_i == 0`、`P_i > 0` | 0 / 0 |
| `per_image_empty_support` | `T_i == 0`、`P_i == 0` | 0 / 0 |
| `per_image_no_valid_pixels` | `V_i` 为空 | 0 / 0 |
| `per_image_degenerate` | `D_i + smooth == 0` | 0 / 0 |

`denominator_scope` 永远是逐图 `"per_image"`，`denominator_is_shared` 永远全为 `False`。空掩膜不会被删除，也不会借用同批其他图片的分母。

## 基本 API

```python
import numpy as np
from segmentation_loss import dice_loss

predictions = np.array([
    [[0.8, 0.2], [0.1, 0.3]],  # 只有一个前景像素
    [[1.0, 1.0], [1.0, 1.0]],
])
targets = np.array([
    [[1.0, 0.0], [0.0, 0.0]],
    [[1.0, 1.0], [1.0, 1.0]],
])

result = dice_loss(
    predictions,
    targets,
    image_ids=["tiny-region", "all-foreground"],
    smooth=1.0,
)

print(result.losses)
print(result.gradients.shape)       # 与 predictions 相同
print(result.valid_pixels)          # [4, 4]
print(result.denominator_status)
print(result.denominator_scope)     # ('per_image', 'per_image')
for row in result.records():
    print(row["image_id"], row["loss"], row["denominator"])
```

主输入布局是 `(batch, spatial...)`；空间维可以是一维、二维或更高维。`valid` 必须与预测同形状，`ignore_index` 指定的目标值视为无效像素。预测默认必须是 `[0, 1]` 概率；logit 输入显式传 `from_logits=True`。

兼容入口包括 `dice_loss_batch`、`soft_dice_loss`、`dice_loss_per_image`（逐图基线）和可复用的 `PerImageDiceLoss`。根目录的 `dice_loss.py` 也导出同一套 API。

## 分片、节点重排与重复像素

`dice_loss_sharded()` 接受任意顺序的 shard/fragment，按 `(image_id, pixel_index)` 恢复图片。规范图片顺序优先使用 `order`；未提供时按 `image_id` 排序。节点编号、分片到达顺序和输入列表顺序都不参与身份。

```python
from segmentation_loss import dice_loss_sharded

shards = [
    {
        "shard_id": "node-b-tail",
        "images": [{
            "image_id": "image-7",
            "order": 7,
            "shape": (2, 3),
            "pixel_indices": [4, 5],
            "predictions": [0.4, 0.9],
            "targets": [0.0, 1.0],
        }],
    },
    {
        "shard_id": "node-a-head",
        "images": [{
            "image_id": "image-7",
            "order": 7,
            "shape": (2, 3),
            "pixel_indices": [0, 1, 2, 3],
            "predictions": [0.1, 0.2, 0.3, 0.4],
            "targets": [0.0, 0.0, 1.0, 0.0],
        }],
    },
]

result = dice_loss_sharded(shards)
```

规则如下：

- 同一 `(image_id, pixel_index)` 的重复载荷完全一致时只计一次，并在 `stats["duplicate_pixels_deduplicated"]` 中计数。
- 同一坐标的重复预测、目标或有效位不一致时抛出 `DuplicatePixelError`，不做静默覆盖。
- 同一图片的 shape 或 `order` 冲突时抛出 `ImageIdentityError`。
- `require_complete=True`（默认）要求每个声明的空间像素至少出现一次；尾图缺像素会抛出 `IncompleteImageError`，不会向前一图借像素。
- 显式设置 `require_complete=False` 时，缺失像素按 0 预测、0 目标补齐，并在有效像素计数中保留其位置。
- 所有图片必须共享输出空间形状；不同 shape 的图片不能合入同一个梯度数组。

分片路径先按图片装配，再调用同一个逐图核心，因此空图、单像素图、全前景图和尾图仍保持独立身份。

## 命令行

```bash
python3 -m segmentation_loss loss \
  --input examples/batch.json \
  --output artifacts/result.jsonl

python3 -m segmentation_loss loss \
  --input examples/shards.json \
  --output artifacts/sharded.json

python3 -m segmentation_loss benchmark \
  --images 2048 --spatial 256 --rounds 3 --check
```

输入 JSON 既可以包含 `predictions`、`targets`、`image_ids`，也可以包含 `images` 数组，或 `shards` 数组。`.jsonl` 输出逐图一行，默认带 `gradient_shape` 和展平的 `spatial_gradient`；传 `--no-gradients` 可省略梯度。

## 精度、吞吐与临时空间

精度路径有三条：

- `dice_loss`：按块进行逐图归约，输入为 `float32` 时也只在块内转成 `float64`，不会复制整批。
- `dice_loss_per_image`：逐个图片串行调用，是吞吐基线，也是独立语义路径。
- `high_precision_dice_reference`：用 80 位 Decimal 对每个浮点输入的精确二进制值重新归约。

正式基准为 `2048` 张图、每图 `256` 像素、3 轮交错计时取中位数：

| 指标 | 实测 | 门槛 |
| --- | --- | --- |
| 批量路径吞吐比 | `8.5x` 以上 | `>= 1.5x` |
| 临时工作区 / 输入 | `6.25%` | `< 120%` |
| `tracemalloc` 峰值 / 输入（含必需梯度输出） | 约 `60%` | 诊断项 |
| 最大损失差 | `1.11e-16` | `< 1e-6` |
| 最大梯度差 | `5.55e-17` | `< 1e-6` |
| 单像素区域保留 | 是 | 必须 |
| 重复像素只计一次 | 是 | 必须 |
| 尾图身份一致 | 是 | 必须 |

工作区按块分配，块内矩阵缓冲上限由 `chunk_elements` 控制，默认 `65536` 个元素。分母、分子和逐图累加器只占 `O(batch)`；必需返回的空间梯度不计入临时工作区。单像素目标不会被连通域过滤、阈值化或合并。

完整机器可读结果见 `artifacts/benchmark-report.json` 和 `artifacts/acceptance-report.json`。

## 目录

```text
segmentation_loss/
  core.py       # 分块逐图 Dice、概率/Logit 梯度、状态
  sharded.py    # 分片身份恢复、重排、重复像素去重、完整性检查
  reference.py  # 80 位 Decimal 高精度基准
  result.py     # DiceResult 与 JSON 记录
  benchmark.py  # 精度、吞吐、临时空间门禁
  cli.py        # loss 与 benchmark 子命令
tests/          # 40 个回归与性能契约测试
acceptance.py   # 6 项端到端验收
run_tests.sh
run_acceptance.sh
```

运行环境要求 Python 3.10+ 与 NumPy；不需要 PyTorch、编译器、网络或外部服务。
