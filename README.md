# RTMP Chunk Stream Parser

一个 C11 实现的 RTMP chunk 流解析器，针对“扩展时间戳出现后重连，消息边界、chunk stream ID 和时间身份错绑”的问题提供按连接隔离的流式解析能力。

解析器处理 RTMP 握手之后的 chunk 层字节流，不实现 RTMP 握手或 AMF 业务语义。它可以直接读取文件或标准输入，也可以作为静态库嵌入其他程序。

## 交付能力

- 每条物理 chunk 输出一个 JSONL 记录，包含：
  - `connection_id`、`connection_generation`：连接身份和重连代次。
  - `csid`、`stream_id`：RTMP chunk stream ID。
  - `message_stream_id`：Type 0 头中的小端 RTMP message stream ID。
  - `fmt`、`chunk_type`、`chunk_type_code`：chunk 头类型。
  - `message_boundary`：`first`、`middle`、`last`、`single`，并附带 `message_start`、`message_complete`、`empty_message`。
  - `timestamp`、`timestamp_field`、`timestamp_source`、`extended_timestamp`：解析后的时间身份、原始 24 位字段、来源和扩展头标记。
  - `message_length`：消息声明总长度。
  - `payload_length`、`chunk_payload_length`：当前物理 chunk 的载荷长度。
  - `offset`、`header_range`、`payload_range`、`message_offset`、`fragment_index`。
  - 错误对象包含 `code_name`、`offset`、`chunk_offset`、`csid` 和可读消息。
- 支持 1、2、3 字节 basic header，覆盖 CSID `2..65599` 的三种编码。
- 支持 Type 0、1、2、3 头压缩、空消息、未知 message type、连续 Type 3 新消息和任意字节切片。
- 扩展时间戳严格按 RTMP 1.0 规范处理：仅当 Type 0/1/2 的 24 位时间字段为 `0xFFFFFF` 时读取 4 字节扩展时间戳；Type 3 不携带扩展字段。
- 每个 CSID 维护独立的头状态、消息长度、时间基、分片进度和未完成消息状态。不同 CSID 的分片可以交错到达，不会互相覆盖。
- 解析器不缓存完整消息载荷。载荷按当前输入缓冲区批量跳过或通过可选回调输出，因此任意 `feed` 切片都不会改变结果。
- 只有在声明的消息长度全部接收后才标记 `message_complete`。截断尾不会发布完整消息。
- Type 3 缺少前导头、长度不匹配、非法 Set Chunk Size、截断头等首个错误会立即停止，并返回稳定错误码和绝对偏移。
- 识别 Type 2 Abort Message：控制消息位于 CSID 2、长度为 4，载荷给出要丢弃的目标 CSID；完整接收后清除目标流的半消息进度。被中止的半消息不会发布，之后的新消息仍可正常使用该流。
- `rtmp_parser_reconnect()` 清空全部流状态和半消息进度，同时递增连接代次；旧连接的状态不会在新连接中复活。

## 构建与验证

```bash
make all          # 构建 build/rtmp-chunk、build/rtmp-test、build/rtmp-bench
make test         # 运行 C 单元测试
make asan-test    # 使用 AddressSanitizer + UndefinedBehaviorSanitizer
make bench        # 运行 64 MiB、3 轮吞吐基准
./run_acceptance.sh
```

一键验收会运行构建、单元测试、ASan/UBSan、64 MiB 性能门禁、11 种读取块大小的 JSONL 字节等价检查和 4 个错误位置负例，并写入：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`
- `artifacts/unit-test.log`
- `artifacts/asan-test.log`
- `artifacts/build.log`

最新干净验收中，2048 槽版本的 `sizeof(rtmp_parser)` 为 `82,368` 字节，低于 `128 KiB` 单连接状态上限；64 MiB 三轮基准测得最佳 `9,993.3 MB/s`、中位 `9,953.0 MB/s`，远超 `250 MB/s` 门禁。并行任务造成 CPU 竞争时数值会下降，但仍保留很大余量；具体数值以 `artifacts/benchmark-report.json` 和 `artifacts/acceptance-report.json` 为准。

## 命令行用法

```bash
# 解析文件并输出 JSONL
./build/rtmp-chunk \
  --connection push-session-5-0032 \
  --generation 1 \
  capture.rtmp > chunks.jsonl

# 从标准输入读取，并按 1 字节块喂入解析器
cat capture.rtmp | ./build/rtmp-chunk --read-block 1 > chunks-split.jsonl

# 显式使用标准输入
./build/rtmp-chunk - < capture.rtmp
```

参数：

- `--connection ID`：写入每条记录的连接身份，默认 `rtmp-connection`。
- `--generation N`：连接或重连代次，默认 `1`。
- `--read-block N`：每次 `read()` 的块大小，默认 `1 MiB`；验收使用 `1..65536` 验证任意分片。
- `--help`：显示完整帮助。

正常输出的每一行都是一个完整物理 chunk 的 JSON 对象。解析失败时，stdout 最后一行输出 `rtmp-chunk-error/1` JSON，进程返回非零。统计信息写入 stderr，不污染 JSONL。

## C API

```c
#include "rtmp_chunk.h"

static void on_chunk(const rtmp_chunk_event *event, void *user_data) {
    (void)user_data;
    /* event 在回调期间有效；需要保留时复制所需字段。 */
    printf("%u %u %s %u\n",
           event->csid,
           event->timestamp,
           rtmp_boundary_name((rtmp_boundary)event->boundary),
           event->chunk_payload_length);
}

rtmp_config config = {0};
config.connection_id = "push-session";
config.generation = 1;
config.on_chunk = on_chunk;

rtmp_parser *parser = rtmp_parser_new(&config);
rtmp_parser_feed(parser, input_buffer, input_length);
rtmp_status status = rtmp_parser_finish(parser);
if (status != RTMP_OK) {
    const rtmp_error *error = rtmp_parser_last_error(parser);
    fprintf(stderr, "%s at %llu: %s\n",
            rtmp_error_code_name(error->code),
            (unsigned long long)error->offset,
            error->message);
}
rtmp_parser_free(parser);
```

## 实现说明

- 固定哈希表容量为 2048 个不同 CSID，使用开放寻址；解析器状态通过编译期 `_Static_assert` 保证小于 128 KiB。
- 头部累积缓冲区为 24 字节，足以容纳最大 basic header、11 字节消息头和 4 字节扩展时间戳。
- 载荷路径只计算消费长度、更新每流剩余量和可选回调，不做整消息复制。
- Set Chunk Size 控制消息只在完整接收并通过 `128..65536` 范围校验后更新后续 chunk 大小；非法值在其载荷起始偏移报错。
- 规范要求 Type 3 不携带扩展时间戳。本实现默认遵循 Adobe RTMP Specification 1.0。个别实现曾在扩展消息的 Type 3 续块后额外写入 4 字节扩展值，这属于非标准变体；当前默认接口不会为该变体放宽帧边界。

## 目录

- `include/rtmp_chunk.h`：公共 C API 和事件结构。
- `src/rtmp_chunk.c`：流式状态机、RTMP 头解析、流隔离和错误定位。
- `src/rtmp_cli.c`：JSONL 命令行入口。
- `tests/rtmp_test.c`：边界、分片、多流、扩展时间戳、错误和重连测试。
- `tests/rtmp_bench.c`：吞吐和状态大小基准。
- `acceptance.py`：可重复的端到端验收器。

