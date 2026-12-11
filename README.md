# RTP 包解析器

本目录提供一个 C11 RTP 解析库、静态库和逐包命令行工具。解析器按 SSRC 维护独立流状态，支持 RTP 序列号回绕、扩展头、填充、零载荷、标记位、重复包和截断包。

## 构建

```sh
make
```

生成内容：

- `build/librtp_parser.a`：解析库
- `build/rtp_tool`：逐包命令行工具

运行测试和吞吐基准：

```sh
make test
make bench
```

## 库接口

主接口定义在 [include/rtp_parser.h](include/rtp_parser.h)：

```c
rtp_parser *rtp_parser_new(void);
void rtp_parser_free(rtp_parser *parser);

int rtp_parse_packet(rtp_parser *parser,
                     const uint8_t *packet,
                     size_t packet_length,
                     rtp_packet_info *info);
```

`rtp_parse_packet` 返回：

- `RTP_OK`：结构有效且不是当前 SSRC 下的重复包
- `RTP_BAD_PACKET`：包结构、版本、填充长度或重复状态存在问题，可识别字段和范围仍会写入 `info`
- `RTP_INVALID_ARG`：调用参数非法
- `RTP_NO_MEMORY`：无法创建新流

所有范围都是相对 RTP 包头的半开区间 `[start,end)`：

- 扩展范围包含 4 字节 RTP 扩展头和扩展数据
- 填充范围包含填充字节及末尾填充长度字节
- 载荷范围只包含 RTP 载荷，不包含扩展头、CSRC 或填充

解析器不复制输入数据，也不遍历载荷。填充开启时只读取最后一个字节来核验填充长度，因此填充核验不会把填充字节纳入载荷范围。

## 流状态和重复包

每个 SSRC 对应一个独立状态，结构大小由 `rtp_stream_state_size()` 返回。当前为 32,792 字节，低于 64 KiB。状态包含 32 KiB 环形序号窗口、最高扩展序号和 SSRC。

不同 SSRC 不共享序号窗口或时间戳相关状态。序列号按 16 位 RTP 回绕语义比较，重复包返回 `RTP_BAD_PACKET` 并设置 `RTP_REASON_DUPLICATE`。

结构无效的包在进入流状态前返回，因此截断包、错误版本、越界扩展头或非法填充不会影响后续任何流。

零载荷包会正常返回。无填充时范围为 `[header_end,header_end)`，有填充时填充范围从载荷结束位置开始。

## 命令行输入和输出

命令行输入由连续帧组成。每一帧以 32 位大端无符号长度前缀开头，后接一个完整 RTP 数据报：

```sh
./build/rtp_tool input.rtpframes
```

每行输出流身份、序列号、时间戳、负载类型、标记位、扩展范围、填充范围、载荷范围和坏包原因。坏包原因以逗号组合，多个原因可同时出现。

示例：

```text
stream_id=0x11223344 seq=1 timestamp=1000 payload_type=96 marker=1 extension=[0,0) padding=[0,0) payload=[12,15) reasons=none
stream_id=0x55667788 seq=2 timestamp=1000 payload_type=96 marker=0 extension=[12,20) padding=[20,21) payload=[20,20) reasons=none
stream_id=0x55667788 seq=2 timestamp=1000 payload_type=96 marker=0 extension=[12,20) padding=[20,21) payload=[20,20) reasons=duplicate
```

## 已覆盖场景

测试位于 [tests/rtp_test.c](tests/rtp_test.c)，覆盖：

- CSRC、扩展头和填充同时存在时的连续偏移
- 序列号 65535 到 0 的回绕
- 回绕后的重复包和窗口内旧序号
- SSRC 隔离，包括相同序列号和相同时间戳
- 零载荷，包括无填充和只有 1 字节填充长度
- 截断固定头、CSRC、扩展头和填充
- RTP 版本错误
- 填充长度为 0 或超过头部后可用字节
- 坏包后同流和其他流继续解析

基准位于 [tests/rtp_bench.c](tests/rtp_bench.c)。当前本机优化构建测得超过 6 GB/s，基准程序以 600 MiB/s 作为通过阈值。实际速度取决于 CPU、编译器和调用方式。
