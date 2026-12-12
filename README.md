# blockstream-parser

增量解析连续拼接的比特币区块。解析器接受任意大小、任意位置的输入分片，
只在交易锁时间字段也完整读取后才发布该交易；同一交易不会因重试或续传获得
新的序号。

## 构建与运行

```bash
cargo build --release
target/release/blockstream-scan blocks.bin > events.jsonl
target/release/blockstream-scan --input blocks.bin
cat blocks.bin | target/release/blockstream-scan
```

输入格式为 `80 字节区块头 + CompactSize 交易数 + 标准 legacy/SegWit 交易`，
可连续拼接任意数量的区块。输出是逐行 JSON；退出码 `0` 表示输入完整，`1`
表示 I/O 或参数错误，`2` 表示格式错误或截断。

## 输出

每笔完整交易输出一行：

```json
{"type":"tx","ordinal":0,"block":0,"index":0,
 "txid":"...","wtxid":"...","coinbase":true,"segwit":false,
 "start":81,"end":146,"locktime_start":142,
 "inputs":{"count":1,"count_offset":85,"start":86,"end":130},
 "outputs":{"count":1,"count_offset":130,"start":131,"end":142},
 "witness":null}
```

- `ordinal` 是跨整个输入流的零基交易序号，恢复分片后保持连续且不重新编号。
- `block` 是零基区块序号，`index` 是区块内零基交易序号。
- `txid` 排除见证数据，`wtxid` 包含见证数据；两者均按比特币惯例显示为反转
  十六进制。
- 所有范围均为半开区间 `[start,end)`，偏移是相对于整个输入流的绝对字节偏移。
- `inputs` 从输入计数字段之后开始，到输出计数字段之前结束。
- `outputs` 从输出计数字段之后开始，到见证区或锁时间字段之前结束。
- `witness` 对 SegWit 交易非空，覆盖所有输入的见证栈；`count` 等于输入数。
- `coinbase` 按结构判定：恰有一个输入，且前序哈希全零、前序索引为 `0xffffffff`。

每个区块结束输出：

```json
{"type":"block_end","block":1,"start":146,"end":227,"tx_count":0,"empty":true}
```

解析失败只输出一个错误事件；`first_bad_offset` 指向首个坏字节。截断时该偏移
等于实际输入末尾：

```json
{"type":"error","offset":85,"first_bad_offset":85,"block":0,
 "tx_index":0,"tx_start":81,"kind":"empty_inputs","message":"..."}
```

完整输入最终输出 `{"type":"end",...}`。错误类型包括 `truncated*`、
`non_canonical_varint`、`invalid_witness_flag`、`empty_inputs`、
`empty_outputs` 和 `duplicate_txid`。

## 解析规则

- CompactSize 必须是规范编码，且允许 `0xfd`、`0xfe`、`0xff` 扩展形式。
- SegWit 标记必须为 `0x00 0x01`；没有输入的 legacy 交易不会被当作成功交易。
- 空输出列表同样拒绝。交易边界依据实际输入/输出/见证计数逐项校验。
- 重复 `txid` 按区块检测，错误偏移指向第二笔重复交易的起点；跨区块重置索引，
  避免误伤历史链中的 BIP30 情况。
- 见证数据按输入数逐个归属。仅交易数正确而见证归属改变时，`txid` 可能不变，
  但 `wtxid` 和见证范围会变化。

库接口：

```rust
use blockstream_parser::BlockStreamParser;

let mut parser = BlockStreamParser::new();
for chunk in chunks {
    for event in parser.feed(chunk) {
        // 完整交易、区块结束或错误事件
    }
}
for event in parser.finish() {
    // End 或截断错误
}
```

## 验证

```bash
cargo test --all-targets
cargo run --release --example benchmark -- blocks.bin
```

测试覆盖空区块、全部紧凑整数形式、任意单字节分片、重复身份、空输入、空输出、
非规范 varint、截断尾、续传编号和见证重分配。

本机 release 抽查中，解析器（不含 JSON 序列化）约为 `480 MiB/s`，
CLI 含 JSONL 输出约为 `270 MiB/s`。固定解析缓冲区小于 128 KiB，不缓存整个
区块；交易身份去重索引按区块范围维护。SHA-256 通过 `sha2` 的 CPU 特性分派
自动使用 SHA-NI，在没有该指令集的平台回退到便携实现。

