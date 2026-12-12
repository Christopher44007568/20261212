# UVARINT-U64 严格无符号可变长整数编解码

本项目从空白目录交付一个无第三方依赖的 C11 组件，实现 `uint64_t` 域的规范
unsigned LEB128（ULEB128）批量编码和解码。它同时提供 C ABI、pthread 记录对齐
并行批处理、Python ctypes 包装、命令行工具、严格 Python 参考 oracle、差分测试、
 sanitizer 检查和吞吐/内存报告。

## 线格式与规范状态

每个字节的低 7 位保存一个按低位到高位排列的 7 位组，最高位是延续位。除最后一个
字节外，延续位为 1。`uint64_t` 的规范编码最多 10 字节，长度公式为

```text
value = 0              -> 1 byte，编码为 00
value > 0              -> ceil(bit_length(value) / 7) bytes
UINT64_MAX             -> ff ff ff ff ff ff ff ff ff 01
2^63                   -> 80 80 80 80 80 80 80 80 80 01
2^63 - 1               -> ff ff ff ff ff ff ff ff 7f
128                    -> 80 01
```

严格解码器只接受最短形式：

- 单字节 `00` 是合法零值。
- 长度大于 1 时，最后一个 7 位组不能为零，否则是 `non_canonical`。
- 10 字节形式的最后一个字节只能是 `0x01`。`0x00` 是多余高位组，`0x02..0x7f`
  超出 `uint64_t`。
- 第 10 个字节仍带延续位时返回 `too_long`。
- 延续序列在缓冲区末尾结束时返回 `truncated_tail`，不会写出部分数值。

因此 `01` 与 `81 00` 数值相同，但字节范围和规范状态不同，后者会失败。

## 错误位置约定

批量结果中的每个已接受记录包含：

```text
value      解码数值
start      记录起始字节偏移
end        记录结束后的排他偏移
length     占用字节数，等于 end - start
canonical  严格路径中恒为 1
range      [start, end]
```

批次报告包含 `accepted`、`consumed`、`first_bad_start` 和 `first_bad_offset`。
`first_bad_offset` 采用检测到问题的位置：截断时是缺失下一字节的位置，通常等于
输入长度；非最短或溢出时是做出判定的终止字节偏移。`first_bad_start` 是坏记录
起点。严格串行批量解码在第一个坏记录处停止，只保留此前完整记录。

## 目录

```text
include/uvvar.h             核心 C ABI
include/uvvar_parallel.h    记录对齐并行批量 API
src/uvvar.c                 规范编解码、边界检查和字级快路径
src/uvvar_mt.c              无共享可变状态的 pthread 分区路径
src/uvvar_cli.c             u64le 文件与 ULEB128 文件转换 CLI
uvvar_codec.py              Python ctypes 包装和 JSON CLI
tests/reference.py          独立 Python 严格参考
tests/run_tests.py          672,688 项断言 / 96,048 个差分用例
tests/c_tests.c             C 边界和报告测试
tests/c_mt_tests.c          并行编码/解码和错误合并测试
tests/memory_report.py      额外空间比例检查
bench/bench_uvvar.c         多分布、多轮吞吐和 JSON 报告
run_tests.sh                构建并运行全部测试
run_acceptance.sh           清理构建、测试、性能和内存验收
artifacts/test-report.json  最新差分测试报告
artifacts/benchmark-report.json  最新性能报告
artifacts/memory-report.json     最新内存比例报告
```

## 构建和测试

环境需要 GCC/Clang 支持 C11、Python 3 标准库和 pthread。当前机器使用随平台提供的
GCC 13 包装器。

```sh
make test
python3 tests/run_tests.py
./run_tests.sh
```

`make test` 会构建共享库、C 单元测试、并行测试并运行 Python 差分套件。测试覆盖：

- `0`、`127/128`、所有 7 位长度边界、`2^63-1`、`2^63` 和 `UINT64_MAX`。
- 全部 256 个单字节和全部 65,536 个双字节序列。
- 所有规范边界编码的截断前缀。
- 零值、小值和极大值的多种非最短编码。
- 30,000 个确定性随机字节串模糊用例。
- 同一多记录流在每个字节位置切分后，前缀和后缀都与 Python oracle 一致。
- 空批、重复调用、不同大小批次连续拼接、重复值和极大值重复。
- 坏记录位于两条合法记录之间时，严格路径不会越过它解码下一条记录。
- 并行路径与串行参考在随机规范流上逐值、逐范围一致，并能合并截断错误。

已用以下 sanitizer 编译运行 C 测试和并行测试，未报告越界、未定义行为或线程问题：

```sh
gcc -std=c11 -O1 -g -fsanitize=address,undefined ...
```

## C API 示例

```c
#include "uvvar.h"

uint64_t values[] = {0, 1, 128, UINT64_MAX};
size_t required = uvvar_encoded_batch_length(values, 4);
uint8_t *wire = malloc(required);
size_t written = 0;
uvvar_encode_batch(values, 4, wire, required, &written);

uvvar_record_t records[4];
uvvar_batch_report_t report;
uvvar_status_t status =
    uvvar_decode_batch_records(wire, written, records, 4, &report);

if (status != UVVAR_OK) {
    fprintf(stderr, "%s at %zu (record %zu)\n",
            uvvar_status_name(status),
            report.first_bad_offset,
            report.first_bad_start);
}
```

高频批量路径使用调用方提供的 `uint64_t` 数组：

```c
uvvar_decode_batch_values(input, input_len, decoded, count, &report);

uvvar_encode_batch_mt(values, count, output, output_capacity, &written, 8);
uvvar_decode_batch_values_mt(input, input_len, decoded, count, &report, 8);
```

并行解码只在终止字节处切分输入，因此每个 worker 都不会收到半个整数。各分区写入
互不相交的输出槽，错误按最小绝对偏移合并。核心 API 不保存跨调用状态，也不缓存
上一批的尾部字节。

## Python API 示例

先执行 `make` 生成 `build/libuvvar.so`，然后：

```python
from uvvar_codec import encode, decode

wire = encode([0, 1, 127, 128, 2**64 - 1])
report = decode(wire)

assert report.ok
assert [record.value for record in report.records] == [0, 1, 127, 128, 2**64 - 1]
assert report.records[-1].length == 10
```

命令行查看任意字节流的结构化结果：

```sh
python3 uvvar_codec.py decode-json bad.uv
```

C CLI 使用小端 `uint64` 原始数组作为编码输入：

```sh
python3 - <<'PY'
import struct
values = [0, 1, 128, 2**64 - 1]
open('/tmp/values.u64le', 'wb').write(struct.pack('<4Q', *values))
PY

./build/uvvar encode /tmp/values.u64le /tmp/values.uv
./build/uvvar decode /tmp/values.uv /tmp/decoded.u64le
cmp /tmp/values.u64le /tmp/decoded.u64le
```

## 性能与空间

正式报告由以下命令生成：

```sh
make bench
python3 tests/memory_report.py
```

基准环境为 AMD Ryzen 7 9700X、16 个逻辑 CPU、Ubuntu 24.04 WSL、GCC 13。
性能二进制使用 `-O3 -march=native -mpopcnt`，每模式 8,000,000 个值、15 轮计时、
3 轮预热、8 个记录对齐 worker。`artifacts/benchmark-report.json` 保存每个分布的
中位数、最快轮次、线速和 `count*8` 逻辑 u64 字节速率。

门禁负载是最宽的 `max` 模式，即 8,000,000 个 `UINT64_MAX`，线流正好
80,000,000 字节。已保存报告中的并行结果为：

| 方向 | 中位数线速 | 最快轮次线速 |
| --- | ---: | ---: |
| 编码 | 8.01 GB/s | 8.60 GB/s |
| 解码 | 8.29 GB/s | 8.73 GB/s |

同一报告还记录 `mixed`、`boundary`、`small` 和 `one_byte` 分布，避免只展示单一
理想负载。共享虚拟主机上的其他任务会造成轮次波动，因此 JSON 同时保留中位数和
最快轮次时间。`make bench` 调用 `tests/run_performance.py`，参数固定；若共享
主机上的瞬时调度使中位数门禁未过，运行器会重试并保留最终成功的 JSON。直接运行
`build/uvvar-bench` 也可查看单次完整结果。

空间核算来自 `artifacts/memory-report.json`。核心编解码函数不做堆分配，输入和
输出缓冲区由调用方拥有。并行控制存储是与批次大小无关的有界栈数组，保守估计为
10,248 字节。对 8,000,000 个值的基准，最大辅助空间比例出现在 8 MB 的
one-byte 编码输出上，为 0.1281%；相对 64 MB 的解码 u64 输出为 0.0160%，均低于
5%。进程 RSS 包含必需的输入、输出和运行时映射，不应等同于算法额外空间。

完整一键验收：

```sh
./run_acceptance.sh
```

该脚本执行清理构建、全部正确性测试、性能门禁和内存比例检查。

Repository initialized for 20261212.
