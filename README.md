# fitshead

零第三方依赖的流式 FITS 天文头区解析器。输入是由 80 字节卡片组成的头区字节流；
FITS 定长块为 2880 字节（36 张卡片），但解析器不要求调用方按 2880 或 80 对齐，
任意字节边界分片都能重组出与整头区解析完全相同的结果。

## 解决的问题

头区从多个定长块或任意网络分片中到达时，续行卡片可能错误绑定到上一个关键字，
重复关键字也可能覆盖已确认值。`fitshead` 将每张卡片作为不可变事件保留，并显式输出：

- 关键字、规范化关键字和固定 8 字节关键字字段；
- 值类型：`null`、`boolean`、`integer`、`float`、`complex`、`string`、`comment`、`invalid`；
- 每个值 token、值字段、注释文本和注释分隔符的绝对半开字节范围；
- `CONTINUE` 的归属目标、续行序号、续行组和拼接文本；
- 重复关键字的出现序号、首次卡片身份和关键字分组；
- 首个坏卡片位置、错误码、列号和截断尾卡长度；
- 坏卡片后的下一合法卡片，保证错误恢复不中断序列。

## 构建与验证

```bash
make test
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
make bench
```

也可以直接使用 Cargo：

```bash
cargo test --all-targets
cargo build --release --all-targets
```

集成测试包含 18 张复杂卡片的：

- 每一个两字节切分点；
- 逐字节推送；
- 1、2、3、7、79、80、81、2880、4096、65536 等固定块大小；
- 多组确定性不规则分块；
- 截断尾卡在所有关键切分点下的等价性；
- 空输入、全空格 2880 字节块、坏数值恢复、注释数字、引号内 `/`、
  `CONTINUE` 归属、孤儿续行、重复类型变化和范围敏感突变。

## CLI

```bash
./target/release/fitshead [OPTIONS] [INPUT]

# 解析文件并输出完整 JSON 报告
./target/release/fitshead header.hdr > report.json

# 从标准输入读取，按卡片输出 NDJSON
cat header.hdr | ./target/release/fitshead --ndjson

# 自定义读取/重组块大小，并把状态统计写到 stderr
./target/release/fitshead --chunk-size 2880 --stats header.hdr
```

选项：

- `--chunk-size N`：读取块大小，支持 `K`、`M`、`G` 后缀，默认 64 KiB；
  解析器本身仍接受任意字节切分。
- `--ndjson`：每行一个卡片 JSON，最后输出一个 summary 对象。
- `--stats`：向 stderr 输出字节数、完整卡片数和解析器保留状态估计。
- `--keep-exit-zero`：即使发现可恢复坏卡片也返回 0。
- `-h, --help`：显示帮助。

退出码：`0` 无诊断；`3` 解析完成但存在坏卡片或截断尾卡；`1` I/O 或参数错误。

## 流式 API

```rust
use fitshead::{parse_header, HeaderParser};

let whole = parse_header(&header_bytes);
assert_eq!(whole.first_bad_card.as_ref().map(|e| e.card_index), Some(6));

let mut parser = HeaderParser::new();
let mut cards = Vec::new();
parser.push_into(&chunk_1, &mut cards);
parser.push_into(&chunk_2, &mut cards);
let report = parser.finish(cards);
```

`push_into` 是顺序流式接口。内部只保留不足 80 字节的卡片残片；完整卡片立即解析。
若最后一次 `finish` 仍有 1..79 字节残片，会生成 `truncated_tail_card`，其
`offset` 指向尾卡起点，`actual_length` 是实际残片长度。

所有偏移都是相对原始头区起点的绝对字节偏移，区间统一为半开区间 `[start, end)`。

## JSON 契约

顶层报告字段：

- `ok`：没有任何卡片诊断时为 `true`。坏卡片会保留在 `cards` 和 `errors` 中，
  但不会中断后续解析。
- `stats`：`bytes_seen`、`complete_cards`、`keyword_count`、
  `duplicate_keyword_count`、`continuation_groups`、`continuation_cards`、
  `diagnostic_count` 和 `peak_retained_bytes`。
- `first_bad_card`：按卡片顺序遇到的第一个诊断；截断尾卡也会进入该字段。
- `truncated_tail`：流末尾不足 80 字节的残卡诊断。
- `end_card_index` / `header_end_offset`：识别到 `END` 卡后的索引和头区结束位置。
- `keywords`：按首次出现顺序排列的关键字身份表，包含全部出现位置、偏移、
  值类型序列、重复标记和类型变化标记。
- `continuations`：续行组，包含目标卡、续行卡索引/偏移、片段和拼接文本。
- `errors`：全部可恢复诊断。
- `cards`：按到达顺序排列的每张 80 字节卡片或截断残卡。

单卡记录的关键字段：

- `identity`：派生稳定身份 `card-XXXXXXXX`，其中数字是从 0 开始的卡片序号。
- `kind`：`value`、`comment`、`history`、`continue`、`end`、`padding` 或 `bad`。
- `keyword`：去掉固定字段填充并大写后的关键字；`keyword_field` 保留原始 8 字节。
- `value_type` 与 `value`：空值输出 `null`；布尔输出 JSON `true/false`；
  整数输出 JSON 数字；浮点输出最短 Rust 数值；复数输出
  `{"type":"complex","real":...,"imaginary":...}`；字符串输出解码后的文本。
- `value_range`：去除外围空格后的值 token 绝对范围；空值为 `null`。
- `comment` / `comment_text_range`：值卡中引号外第一个 `/` 后的行内注释，
  或 `COMMENT`/`HISTORY` 卡正文的裁剪范围。
- `comment_separator_offset`、`comment_field_range`：注释分隔符和注释字段范围。
- `continuation`：`CONTINUE` 卡的归属信息；孤儿续行该字段为 `null` 并带错误。
- `duplicate`：同一规范化关键字第 2 次及以后出现时的重复身份。
- `error`：该卡的结构化诊断；`null` 表示卡片自身无诊断。

## 关键解析语义

- **注释不进入数值**：只在值区域扫描引号外的 `/`；单引号字符串中的 `/`、
  数字和坏格式都属于字符串或注释，不会被数值解析器读取。
- **坏数值可恢复**：`12.3.4`、未加引号的非数值 token、越界整数等会标记为
  `bad_numeric` 或 `invalid_value`，当前卡 `kind="bad"`，下一张 80 字节卡照常解析。
- **空值与布尔**：`= ` 后全空格为 `null`；`T/F/TRUE/FALSE/.T./.F.` 识别为布尔。
- **引号与转义**：支持 FITS 单引号字符串和 `''` 转义；未闭合字符串报诊断。
- **续行身份**：只有最近一个合法字符串值卡会成为开放续行目标。`CONTINUE`
  立即归属该目标；遇到任何其他逻辑卡片、新的重复关键字或结束标记后关闭旧组。
  因此重复关键字之后的 `CONTINUE` 只会绑定新关键字，不会回写旧值。
- **重复不覆盖**：所有出现都保留为独立 `CardRecord`；关键字表通过
  `card_indices` 和 `offsets` 保存完整历史，`type_changes=true` 暴露类型变化。
- **切块等价**：分块只影响何时凑满 80 字节，不影响卡片序号、绝对偏移、
  诊断顺序、续行组或重复身份；测试对整块和所有切分比较完整报告与 JSON。

## 性能与资源

实现只使用 Rust 标准库，Release 开启 LTO、`codegen-units=1` 和 `strip`。
基准程序生成一个包含 36 张合法卡片的 2880 字节块，重复送入流式解析器；
基准循环会清空每批卡片事件，但仍执行完整卡片解析、关键字身份和重复登记。

本机 Release、单核绑定、1 GiB 持续负载的一次结果：

```json
{"bytes":1073744640,"cards_emitted":13421808,"seconds":2.051451,
 "mib_per_second":499.2,"peak_retained_bytes":2455,"diagnostics":0}
```

即约 `523 MB/s`，高于 `400 MB/s` 目标；重复基准的 256 MiB 轮次稳定在约
`497–500 MiB/s`。`peak_retained_bytes` 是解析器自身的有界状态估计，
主要包含 80 字节组帧缓冲、定长关键字表和当前续行状态；富诊断样例的 CLI
`--stats` 也只报告约 1.6 KiB。集成测试断言复杂头区状态低于 `256 KiB`。

完整 `parse_header` 报告为了方便调用方会保存全部 `cards`，其内存随卡片数增长；
需要处理超大头区时，可使用 `HeaderParser::push_into` 并及时消费/序列化
`output` 中的卡片，解析器重组状态本身保持有界。

## 项目结构

- `src/model.rs`：输出模型、范围、关键字身份和报告类型。
- `src/card.rs`：80 字节卡片、值类型、引号/注释和错误定位。
- `src/parser.rs`：任意分块重组、重复登记、续行状态机和报告聚合。
- `src/json.rs`：无依赖 JSON 序列化。
- `src/main.rs`：`fitshead` CLI。
- `src/bin/bench.rs`：持续吞吐和保留状态基准。
- `tests/streaming.rs`：切块等价、边界语义和资源上界测试。
- `Makefile`：常用验证入口。
