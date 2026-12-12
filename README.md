# RGB565 A1 批量打包与还原

本项目从空目录交付一个零第三方 Python 依赖的批量编解码能力。它把 RGBA8888 帧打包成独立的小端 RGB565 颜色平面和按行字节对齐的 A1 透明位平面，再还原为逐像素 RGBA 与 JSONL 诊断记录。

项目针对题面中的边界故障设计。奇数宽度行尾的填充位不会被当作像素，截断的透明平面不会跨帧补洞，透明位也不会写入 RGB565 颜色字。每帧都有独立文件、长度、校验和与可写区间，连续调用和重复帧不共享状态。

## 一键核验

在 Ubuntu 24.04、Python 3.12、GCC 13 和 GNU Make 环境中运行。

```bash
bash verify.sh
```

该脚本依次执行 C 边界单元测试、156 项端到端验收、10 倍性能门禁和 5% 额外内存门禁。最近一次完整运行结果为全部通过。

关键证据文件。

- [acceptance-report.json](artifacts/acceptance-report.json)
- [benchmark-report.json](artifacts/benchmark-report.json)
- [memory-report.json](artifacts/memory-report.json)
- [verify.sh](verify.sh)
- [acceptance.py](acceptance.py)

## 实测门禁

性能基准使用 1024×1024、1,048,576 个像素，交错运行 7 轮并先预热 2 轮。朴素基线是 [reference.py](rgb565plane/reference.py) 中显式逐像素循环的打包与还原，优化路径是 [rgb565plane.c](src/rgb565plane.c) 的 C11 内核和 ctypes 绑定。两条路径的颜色平面、透明平面和还原 RGBA 必须完全一致。

| 指标 | 实测值 | 门槛 | 结果 |
| --- | ---: | ---: | --- |
| 朴素逐像素中位耗时 | 0.569313 秒 | 对照 | - |
| C11 优化路径中位耗时 | 0.009322 秒 | - | - |
| 中位加速比 | 61.073951× | ≥ 10× | 通过 |
| 最佳轮次加速比 | 61.360123× | 参考 | 通过 |
| 逐像素结果一致性 | 完全一致 | 必须一致 | 通过 |

内存探针使用 4096×4096、16,777,216 个像素和按行流式读写。逻辑 I/O 字节数为 205,520,896，流式行缓冲与 RSS 增量的辅助内存估计为 221,696 字节，占比 0.001079，即约 0.108%。门槛为输入输出之外最多 5%，结果通过。

共享主机上的绝对耗时会随并发任务变化。门禁使用同进程、同数据、交错轮次的中位时间比，并要求正确性先通过。

## 批次格式 `rgb565-plane-batch/v1`

打包输出是一个目录 bundle。

```text
<bundle>/
  manifest.json
  pack-report.json
  frames/
    0000-<frame-id>.color.rgb565
    0000-<frame-id>.alpha.a1
    0001-<frame-id>.color.rgb565
    0001-<frame-id>.alpha.a1
```

### RGB565 颜色平面

每个像素固定占 2 字节，使用小端存储。

```text
word = (red5 << 11) | (green6 << 5) | blue5
color[2i]     = word & 0xff
color[2i + 1] = word >> 8
```

RGBA8888 到 RGB565 的量化为 `red5 = r >> 3`、`green6 = g >> 2`、`blue5 = b >> 3`。还原时使用位复制扩展到 8 位。

```text
r8 = (red5 << 3) | (red5 >> 2)
g8 = (green6 << 2) | (green6 >> 4)
b8 = (blue5 << 3) | (blue5 >> 2)
```

因此纯红 `(255,0,0)` 编码为 `0xF800`，还原为 `(255,0,0)`。纯绿编码为 `0x07E0`，纯蓝编码为 `0x001F`，全白为 `0xFFFF`，全黑为 `0x0000`。

### A1 透明位平面

透明平面采用 `row_msb` 布局。每行从新的字节边界开始，行字节数为 `ceil(width / 8)`。行内像素按从左到右排列，第一个像素使用最高位。

```text
row_bytes = ceil(width / 8)
byte_index = y * row_bytes + (x >> 3)
bit_index  = 7 - (x & 7)
transparent = source_alpha < alpha_threshold
```

默认阈值是 128。源 alpha 小于阈值时该位置 1，表示透明，还原 alpha 为 0。否则该位为 0，还原 alpha 为 255。若要只把精确 alpha 0 视为透明，输入清单可设置 `alpha_threshold: 1`。

奇数宽度时，每行最后一个字节的未使用位是填充位。打包内核会清零这些位，还原器只读取前 `width` 个像素位。例如宽度 3 的一行只有 1 个字节，有效位为 3，填充位为 5。最后一个像素位于 bit 5，而不是 bit 6 或下一行。

颜色平面和透明平面始终是两个独立数组。透明信息不会写入 RGB565 字的高位或颜色分量。

### 可写区间

`manifest.json` 的每个 frame 都包含 `writable_interval`。它给出整帧像素序号区间、颜色字节区间、逻辑透明位区间、透明存储字节区间、每行区间和填充位数。

关键字段包括。

| 字段 | 含义 |
| --- | --- |
| `pixel_start` / `pixel_end_exclusive` | 帧内像素序号的半开区间 |
| `color_byte_start` / `color_byte_end_exclusive` | RGB565 文件中该帧颜色字节范围 |
| `alpha_bit_start` / `alpha_bit_end_exclusive` | 按像素顺序的逻辑 A1 位范围 |
| `alpha_byte_start` / `alpha_byte_end_exclusive` | 行对齐 A1 文件的实际字节范围 |
| `alpha_row_bytes` | 每行占用的字节数 |
| `alpha_padding_bits_per_row` | 奇数宽度行尾的填充位数 |
| `rows[]` | 每一行的像素、字节和有效位区间 |

每个像素记录还包含 `row_writable_interval` 和 `edge` 身份，可单独核对首列、末列、首行、末行和四角。

## 输入目录

支持两种输入方式。

### 清单输入

在输入目录放置 `manifest.json`。

```json
{
  "schema": "rgb565plane-input/v1",
  "frames": [
    {
      "id": "odd-width-frame",
      "width": 3,
      "height": 1,
      "path": "frame_3x1.rgba",
      "alpha_threshold": 128
    }
  ]
}
```

`path` 相对于清单文件所在目录。每个 `.rgba` 文件必须是未经压缩的 RGBA8888 字节流，长度等于 `width * height * 4`。

### 文件名约定输入

没有清单时，扫描输入目录中的 `*.rgba`，文件名必须符合 `<id>_<width>x<height>.rgba`。

```text
frame_000_1920x1080.rgba
edge_3x1.rgba
```

示例生成器会创建覆盖黑、白、奇数宽和重复内容的小型输入。

```bash
python3 examples/make_demo_input.py /tmp/rgb-demo-input
```

## 命令行用法

打包一个目录。

```bash
PYTHONPATH=. python3 -m rgb565plane pack \
  examples/demo-input /tmp/rgb-bundle \
  --backend native
```

还原一个 bundle。

```bash
PYTHONPATH=. python3 -m rgb565plane restore \
  /tmp/rgb-bundle /tmp/rgb-restored \
  --backend native
```

还原目录中会生成。

- `0000-<frame-id>.rgba` 等逐帧 RGBA8888 文件
- `restore-report.json` 每帧状态、通道统计、输出文件和失败原因
- `pixel-records.jsonl` 每个像素一行的完整诊断记录

也可以使用可执行包装器。

```bash
./bin/rgb565plane selftest
./bin/rgb565plane bench --check --json-out artifacts/benchmark-report.json
```

CLI 退出码约定。

| 退出码 | 含义 |
| ---: | --- |
| 0 | 打包或还原全部成功 |
| 2 | 输入参数、清单或 bundle 格式存在致命错误 |
| 3 | 批次已处理，但至少一个帧发生解码失败，报告中包含原因 |

## 像素记录字段

`pixel-records.jsonl` 中每条记录包含题面要求的全部结果。

```json
{
  "frame_id": "all-white-3x1-odd-width",
  "frame_index": 1,
  "pixel_index": 2,
  "x": 2,
  "y": 0,
  "red": 255,
  "green": 255,
  "blue": 255,
  "rgb565": 65535,
  "alpha_bit": 0,
  "transparent": false,
  "alpha": 255,
  "writable": true,
  "writable_interval": { "alpha_row_bytes": 1, "alpha_padding_bits_per_row": 5 },
  "row_writable_interval": { "row": 0, "valid_bit_count": 3, "padding_bit_count": 5 },
  "edge": { "left": false, "right": true, "top": true, "bottom": true, "role": "top-right" },
  "error": null
}
```

损坏帧不会生成伪装成有效像素的记录。`restore-report.json` 的 `failures` 数组会给出稳定错误码、帧身份、实际长度、期望长度和原因。

## Python API

```python
from rgb565plane import Frame, pack_batch, restore_packed, write_packed_bundle, restore_bundle

frame = Frame(
    frame_id="edge-3x1",
    width=3,
    height=1,
    rgba=bytes([
        255, 0, 0, 255,
        0, 255, 0, 255,
        0, 0, 255, 0,
    ]),
)

packed = pack_batch([frame], backend="native")
restored_rgba = restore_packed(packed[0], backend="native")

write_packed_bundle("build/bundle", packed, batch_id="demo")
result = restore_bundle("build/bundle", "build/restored")

assert result.ok
assert restored_rgba == bytes([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 0])
```

目录级流水线也可以直接调用。

```python
from rgb565plane import pack_directory, restore_directory

manifest = pack_directory("input-dir", "output-bundle", backend="native")
result = restore_directory("output-bundle", "restored-dir", backend="native")
```

## 失败原因

验收器主动构造并核对了以下故障。

| 错误码 | 触发条件 |
| --- | --- |
| `invalid_frame` | 尺寸、阈值或 RGBA 长度非法 |
| `invalid_bundle` | `manifest.json` 缺失、JSON 错误、schema 或版本不支持 |
| `missing_color_file` | RGB565 文件缺失 |
| `missing_alpha_file` | A1 透明位平面缺失 |
| `color_plane_truncated` | 颜色字节少于 `width * height * 2` |
| `alpha_plane_truncated` | 透明字节少于 `height * ceil(width / 8)` |
| `color_checksum_mismatch` | 颜色文件与清单 SHA-256 不一致 |
| `alpha_checksum_mismatch` | 透明文件与清单 SHA-256 不一致 |
| `unsupported_alpha_layout` | 遇到未声明支持的位布局 |
| `native_pack_failed` / `native_restore_failed` | C 核返回容量或参数错误 |

批次还原会逐帧捕获错误。中间帧损坏时，前后的有效帧仍会还原，失败帧不会从上一帧或下一帧借用字节。

## 已覆盖的对抗场景

[acceptance.py](acceptance.py) 包含 156 项检查和 7 个场景组。

- 全黑和全白，覆盖 1×1、2×3、3×2、5×5、31×17 等尺寸。
- 21 种奇偶宽高组合，包括 1×N、N×1、3×1、65×1、97×3 和 100×3。
- 每个几何矩阵都与独立逐像素公式比较 RGB565 字、扩展通道、alpha 位和填充位。
- 重复内容帧和相同 `frame_id` 的重复帧，确认序号、文件和还原结果不合并。
- 同一进程内 20 次交替尺寸连续调用，以及两个 bundle 的连续还原。
- 截断奇数宽度 alpha 尾字节、删除透明文件、截断颜色平面、翻转 alpha 字节和损坏 manifest。
- CLI 子进程打包、还原、JSONL 字段、第二次连续 CLI 调用和损坏批次退出码。
- 轻量性能门禁和 2048² 内存探针。

C 单元测试 [tests/c_units.c](tests/c_units.c) 另外固定了 3×1 的 MSB 位掩码、2×2 行独立 alpha、容量检查和极性检查。

## 目录结构

```text
rgb565plane/          Python 包、绑定、格式、CLI、基准和流式 I/O
src/rgb565plane.c      C11 行内核与整帧 ABI
tests/c_units.c        C 边界单元测试
tests/memory_budget.py 独立 RSS/辅助内存门禁
examples/              示例输入生成器
acceptance.py          无第三方依赖的端到端验收器
benchmark.py           10 倍性能门禁入口
verify.sh              一键完整核验
Makefile               构建共享库和 C 测试
artifacts/             验收、性能和内存 JSON 证据
```

## 实现说明

C 热核使用按行循环和直接字节存储，不做逐像素堆分配。Python ctypes 层只负责缓冲区、参数类型和结果转换。内存探针使用按行读写，每行缓冲为 `4*width + 2*width + ceil(width/8)` 字节加少量文件缓冲。

如果需要在没有 C 编译器的环境中检查语义，可以设置 `RGB565PLANE_DISABLE_NATIVE=1` 或向 CLI/API 传入 `backend="reference"`。该路径是明确的朴素逐像素实现，不应用于证明 10 倍性能；性能和内存门禁由 `verify.sh` 使用 C11 路径执行。
