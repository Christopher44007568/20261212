# bgpstream — BGP UPDATE 流解析器

从字节流（含乱序分片）中重组并解析 BGP 消息，逐条输出对等体身份、属性
顺序、原始字段范围、可达/撤销前缀和首个错误位置。

## 构建与测试

```sh
go test ./...          # 全部测试（含 300 MB/s 吞吐断言）
go test -race ./...
go build ./cmd/bgpparse
```

也可以运行 `make acceptance` 或 `./scripts/acceptance.sh`：前者执行
`go vet`、完整测试、构建和 256 MiB CLI 基准；脚本会把 Go 临时目录放到
仓库内 `.tmp/`，避免共享 `/tmp` 空间不足。

## CLI

```sh
bgpparse stream.bin        # 解析原始 BGP 消息流，stdout 输出 JSONL
bgpparse -bench -mb 512    # 吞吐基准（低于 300 MB/s 退出码非零）
bgpparse -gen s.bin -mb 64 # 生成合成流
```

每条消息输出一个 JSON 记录：

```json
{"seq":1,"stream_offset":29,"length":75,"type":"update",
 "peer":{"version":4,"asn":65001,"asn4":65001,"id":"192.0.2.1"},
 "withdrawn_range":[21,26],"attrs_range":[28,46],"nlri_range":[46,75],
 "attr_order":[{"type":1,"flags":64,"known":true,"range":[28,32],"value_range":[31,32]}],
 "withdrawn":["203.0.113.0/24"],"nlri":["198.51.100.0/25"],
 "error":{"kind":"prefix_truncated","offset":38}}
```

- `peer` 来自会话中最近一个合法 OPEN。OPEN 严格按 RFC 4271 的固定布局
  读取：BGP Identifier 位于 body 偏移 5..8，Optional Parameter Length
  位于 body 偏移 9；版本必须为 4，否则记录 `version_mismatch` 且不建立
  对等体。可选参数边界会校验，并从 AS4 capability（code 65）读取 4 字节
  ASN；普通 2 字节 ASN 同时写入 `asn` 和 `asn4`。
- `withdrawn_range` / `attrs_range` / `nlri_range` 与每个属性的
  `range` / `value_range` 都是消息内半开字节区间。
- `attr_order` 按线上顺序记录全部属性（含未知类型）及其标志位。
- `withdrawn` / `nlri` / `attr_order` 对 UPDATE 恒为非 nil：空可达集、
  纯撤销更新、空更新是三种可区分的状态。
- `0.0.0.0/0` 和 `::/0` 是合法默认路由；长度字节为 0 的前缀段不会被
  当成空段，也不会与“撤销集合为空”混淆。
- 属性标志按 RFC 分类核验：保留低 4 位必须为 0；类型 1/2/3/5/6 是
  well-known 且 optional 位必须清零；其他类型（含 MED type 4、
  AGGREGATOR type 7 和未知属性）必须设置 optional 位。
- 除经典 IPv4 撤销段和 NLRI 外，type 14/15 的 MP_REACH/MP_UNREACH 会
  按 AFI 解码 IPv4/IPv6 前缀、下一跳和消息内偏移，结果放在
  `mp_attributes`，并保留属性下标与原始范围。
- `error` 是首个错误的种类与消息内偏移；出错偏移之后的内容不生效。

## 语义要点

- **撤销不混入可达**：撤销段与 NLRI 段独立解析，重连（`Reset`）后会话
  状态（缓冲、对等体、序号）全部清零，不串线。
- **未知属性不吞边界**：按声明长度跳过（扩展长度标志生效），属性边界
  与标志位（保留位、optional 位与 well-known 一致性）逐一核验。
- **半属性不生效**：记录只在整条消息收齐后发出；消息内解析遇首个错误
  即停，其后的属性/前缀不出现在记录里。
- **重复前缀**：段内（撤销段、NLRI 段各自）检测，记入 `duplicates`，
  不致命。
- **归属一致性**：记录保留完整 `attr_order`（类型、标志、Known、
  `range`、`value_range`）。相同前缀集但属性顺序或等长属性互换会产生
  不同记录；富语料差分测试还覆盖 MP 属性中的前缀归属。
- **分片重排**：`FeedSegment(off, data)` 接受乱序片段，缺口填上后按序
  生效；乱序缓冲上限 32 KiB。
- **截断尾字段**：流在消息中途结束（`Finish`）报 `truncated_message`；
  消息内字段越界报对应错误与偏移。
- **属性归属**：相同前缀集、不同属性顺序/归属的记录必然不同，参考
  比较（`TestStreamMatchesCompleteMessageReference`）按完整消息逐字段
  对齐。

## 性能与状态

- 吞吐：当前环境（20 核、Go 1.27、共享负载）中，256 MiB 分块吞吐测试
  多次实测约 347–392 MB/s；`BenchmarkParseStream` 约 455 MB/s；
  512 MiB CLI 基准约 381–406 MB/s。`TestThroughputAtLeast300MBps`
  固定断言 ≥300 MB/s，race 构建下跳过该性能断言。
- 单连接状态：`Conn` 结构体约 4.0 KiB（含 4 KiB 组装缓冲），乱序载荷
  上限 `DefaultOOOCap = 32 KiB`；`TestConnStateSize` 同时断言结构体和
  结构体加上 OOO 上限都低于 128 KiB。
- 热路径直接从调用方切片解析，经典 IPv4 前缀每段共享一次字符串后备分配；
  `FeedEach` 回调式发出避免记录切片。MP/IPv6 明细只在遇到 type 14/15
  时分配，不增加普通 BGP 流的热路径负担。

## 布局

- `bgp/message.go` — 完整消息解析（参考实现），OPEN/UPDATE/属性边界核验
- `bgp/prefix.go` — 前缀解码、重复检测、定长渲染
- `bgp/mp.go` — IPv6 前缀与 RFC 4760 MP_REACH/MP_UNREACH 解码
- `bgp/session.go` — 连接状态、流重组、乱序缓冲、重连复位
- `bgp/record.go` / `bgp/errors.go` — 输出记录与错误种类
- `bgp/synth.go` — 消息构造与合成流（测试/基准/CLI 共用）
- `bgp/parse_test.go`、`bgp/session_test.go`、`bgp/prop_test.go`、
  `bgp/enhanced_test.go` — 契约、随机差分、分片、状态和增强回归
- `cmd/bgpparse` — CLI
- `Makefile`、`scripts/acceptance.sh` — 一键测试与性能验收

## 本轮验证

- `go vet ./...` 通过。
- `go test ./... -count=1` 全部通过，包含原有 24 个测试和新增 OPEN 偏移、
  MED/AGGREGATOR 标志、默认路由、IPv6/MP-BGP、双连接隔离、逐字节截断、
  1..64 字节分块差分。
- `go test -race ./... -count=1` 通过。
- `scripts/acceptance.sh` 可执行完整测试并运行 256 MiB 吞吐门槛。
- CLI 对 1 MiB 合成流输出 10842 条 JSONL；截断到 731 字节时输出 10 条
  完整记录和一条 `truncated_message`，偏移为 49。
