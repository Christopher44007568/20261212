# dns-stream

无第三方依赖的 DNS-over-TCP 流式解析器。它把任意 TCP 分段重新组成标准的
`u16 BE length + DNS message` 帧，并对完整 DNS 报文做严格解析；输出问题名、
资源记录类型、消息内/流内原始范围、压缩指针路径和首个坏偏移。

## 核心保证

- **半报文不发布**：`DnsStream::feed` 只在两字节长度和声明的报文负载全部到齐后
  返回帧报告；任意前缀、1 字节切分或跨 chunk 的长度头都保持缓冲。
- **不跨报文复用压缩缓存**：每个帧使用独立的消息缓冲区和名称解析过程。压缩指针
  只在当前 DNS 报文内有效，不会读到上一帧或更早报文的名字缓存。
- **指针完整核验**：跟随所有压缩跳，记录每一跳的 `offset -> target`；检查越界、
  保留标签、标签过长和指针环。环会保留已走过的路径，并在检测到回边的位置给出
  首个坏偏移。
- **声明长度是硬边界**：未知类型只按 `RDLENGTH` 跳过并保留原始字节和范围，不会
  按类型语义越过声明长度；TXT 每个 character-string 也必须落在 RDATA 内。
- **坏帧不吞后续帧**：TCP 帧边界由长度前缀确定。DNS 内容错误只让当前帧产生
  `error` 报告，重组器仍消费完整声明帧并继续解析下一合法帧。
- **切分等价**：同一条字节流按整块、固定块、1 字节、随机切点喂入时，
  `FrameReport` 序列逐字段相等；测试覆盖 1/2/3/7/64/257/1024/4096 和确定性随机切分。

## 验证

```bash
./scripts/verify.sh
```

该脚本执行 `cargo fmt --check`、`cargo clippy -D warnings`、全部测试和 release
构建。当前仓库包含 14 个集成测试（核心协议、流式切分、对抗报文、CLI、随机 fuzz）。

基准使用与题目工作量一致的合成流：8101 个 16564 字节 DNS 报文、每帧 3 个问题和
12 条记录，总 TCP 字节数 `134201166`，问题总数 `24303`，记录总数 `97212`。

```bash
./scripts/bench.sh
```

本机 release 实测（共享容器，数值会有波动）：

| chunk | MB/s | MiB/s | 耗时 | parser state |
|---:|---:|---:|---:|---:|
| 64 | 3535.30 | 3371.52 | 0.0380 s | 16644 B |
| 1024 | 6148.90 | 5864.04 | 0.0218 s | 16644 B |
| 4096 | 6632.97 | 6325.69 | 0.0202 s | 16644 B |

三档均远高于 `350 MB/s` 下限。`parser_state_estimate_bytes` 包含 `DnsStream`
对象和当前帧负载容量；DNS TCP 长度为 `u16`，单报文负载上限 65535 字节，因此
活动单报文状态低于 64 KiB。机器生成的 JSON 保存在
`artifacts/dns-stream/bench-rust-chunk-*.json`。

## 命令行

```bash
cargo run --release -- --format ndjson sample.dns-stream
cat sample.dns-stream | cargo run --release -- --format json --chunk-size 1 -
target/release/dns-stream file.bin --chunk-size 64 --format json
```

默认 `ndjson`，一行一个帧；`--format json` 输出帧数组。合法帧退出码为 0；
命令或输入错误为 2；流中存在解析错误或不完整尾帧时仍输出报告并返回 3。

## 坐标约定

压缩指针的 `offset`、`target` 以及 `pointer_path` 中的跳点均为 **DNS 消息相对
偏移**（不含 TCP 两字节长度前缀），与 DNS 线格式一致。

每个 JSON 帧同时提供：

- `message_range` / 名称和记录的 `message_range`：DNS 消息内范围。
- `raw_range` / `absolute_offset`：在完整 TCP 字节流中的绝对范围，包含长度前缀和
  之前所有帧。
- 顶层 `first_bad_offset`：流内绝对首个坏偏移。
- `error.offset`：消息相对坏偏移；`error.absolute_offset`：流内绝对坏偏移。

## 库 API

```rust
use dns_stream::{parse_tcp_stream, DnsStream};

let bytes = std::fs::read("sample.dns-stream")?;
let result = parse_tcp_stream(&bytes);
for frame in &result.frames {
    println!("frame {} status {:?}", frame.index, frame.first_bad_offset());
    for question in &frame.report.questions {
        println!("{} type {}", question.name.display_name(), question.qtype);
    }
    for record in &frame.report.records {
        println!("{} {} {:?}", record.name.display_name(), record.rtype, record.range);
    }
}

let mut parser = DnsStream::new();
for chunk in incoming_chunks {
    let frames = parser.feed(chunk);
    // Only complete, fully framed messages are returned here.
}
if let Some(trailing) = parser.finish() {
    // A truncated final length prefix/payload is reported once at close.
}
```

`parse_split_stream(&[chunk])` 可直接验证任意切分；`parse_message(&dns_message)`
用于不带 TCP 长度前缀的整块 DNS 报文等价解析。

## 覆盖的题目场景

- 多问题：不同 QTYPE/QCLASS、顺序、名称标签和问题范围。
- 长 TXT：多个 character-string、255 字节块、空字符串和总 RDLENGTH 边界。
- 未知类型：数字类型、`UNKNOWN(n)` 名称、原始 RDATA hex 和精确跳过。
- 重复记录：相同名称/类型/RDATA 的多条 RR 全部保留，全局序号和范围不同。
- 压缩环：两跳环、自指/越界指针、环路径和首个坏偏移。
- 半报文：所有前缀均无提前事件，补齐后与整块解析一致；EOF 尾半报文单独报告。
- 坏报文恢复：环、RDATA 越界和内部错误长度后，下一合法帧仍被解析。
- 跨报文隔离：相同消息偏移在不同帧中解析为各自名称，不共享缓存。

## 代码结构

- `src/model.rs`：稳定数据模型、范围、指针跳、错误类型和 RR 类型名。
- `src/name.rs`：DNS 名称/压缩链解析、环检测和路径记录。
- `src/message.rs`：12 字节头、四个 section、问题/RR/TXT/常见 RDATA 解析。
- `src/stream.rs`：TCP 长度帧重组、增量喂入、尾半报文和状态估算。
- `src/json.rs` / `src/json_frame.rs`：零依赖 NDJSON/JSON 输出和双坐标。
- `src/main.rs`：命令行入口。
- `tests/`：确定性协议、流式等价、对抗、CLI 和 fuzz 测试。

本项目只解析 DNS wire 格式与 TCP 分帧，不进行网络 I/O，也不执行 DNS 策略校验；
所有解析均为同步、无全局可变状态。

Repository initialized for 20261212.
