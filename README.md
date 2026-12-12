# ncstream

流式解析 NetCDF classic（CDF-1）及 64-bit offset（CDF-2）头区，输出可直接
比对的维度身份、变量绑定、属性字节范围、记录布局、精确数据偏移和首个错误
位置。解析只读取头区，不把气候数据体载入内存。

## 构建与测试

```bash
make                 # 生成 ./ncstream
make test            # Rust 单元/集成测试
make bench FILE=...  # 全文件读吞吐测量
```

也可以直接使用：

```bash
cargo build --release
./target/release/ncstream FILE.nc --compact
```

## 命令行

```text
ncstream [inspect] [OPTIONS] <FILE|->
ncstream bench [OPTIONS] <FILE|->

  --chunk-size <BYTES|K|M|G>  输入/重组块大小，默认 64K
  --reverse                   将头区分块逆序重放后再解析
  --compact                   单行 JSON
  --stats                     将实际峰值状态字节数写到 stderr
```

`-` 表示 stdin。头区有效时退出码为 `0`；格式错误/头区截断为 `2`，此时仍会
在 stdout 输出已解析出的部分元数据及 `first_error`。I/O 或参数错误退出码为
`1`。

## JSON 契约

顶层字段：

- `format`, `version`, `offset_size`: `classic`/`64-bit-offset` 与偏移宽度。
- `numrecs`, `record_length`: 记录数；STREAMING 且无法从文件长度确定时为
  `null`。
- `record_size`: 一个记录占用的字节数，即全部记录变量实际槽位之和。
- `header.end`: 头区结束/首个数据区候选偏移，半开区间 `[0, end)`。
- `dimensions`: 每维含 `id/index`, `name`, `length`（记录维取实际记录数）,
  `declared_length`（原始编码值）, `effective_length`, `unlimited`,
  `zero_length`, `name_range`, `length_offset`。
- `variables`: 每变量含 `id/index`, `dimids/dimensions`,
  `dimension_names`, `type`, `declared_vsize`, `computed_vsize`,
  `value_bytes`, 原始 `begin`, `begin_offset`, `record`,
  `record_offset`, `record_slab_size`, `data_range`, `name_range`, 以及
  保序的 `attributes`。
- `global_attributes`: 全局属性；每个属性含类型、元素数、半开
  `range`（名字到填充结束）和 `value_range`（不含尾部填充）。
- `first_error` / `error`: 首错对象，含 `offset`, `field_offset`,
  `field`, `code`, `message`；无错误时为 `null`。

所有区间均为原文件绝对字节偏移的半开区间。变量的 `begin` 保留头区原始值，
不会重算或归一化；`record_offset` 是变量槽在一条记录中的相对偏移。

## 格式语义

- classic 头部的 `dim_length == 0` 标记记录维；实际记录数由 `numrecs`
  单独保存，空记录 `numrecs == 0` 不会丢失记录几何。
- `unlimited` 与 `zero_length` 是两个独立字段。第一个零长度编码维作为记录
  维（`unlimited: true, zero_length: false`）；后续零长度维仍保留为独立
  维度（`kind: "zero-length"`），不会与记录维合并。
- 维度按头区顺序赋稳定的 `id`；变量的 `dimids` 精确保留原顺序及重复 ID。
- 属性按头区顺序编号并限制在所属变量内；属性顺序、范围边界都不会改变绑定。
- 记录变量按声明顺序交错。单一 `char`/`byte`/`short` 记录变量采用规范中的
  无填充记录步长，而 `vsize` 仍如实输出其声明值。
- 空定义、标量、重复维度、非矩形/非连续长度组合都按实际 `dimids` 计算，
  不会补成矩形。
- 头区任一路径的尾部截断按 EOF 字节报告首错；非法字段按首个违规字节报告。

## 流式 API

```rust
use ncstream::{HeaderParser, to_json};

let mut parser = HeaderParser::new();
parser.push_at(0, &first_chunk)?;
parser.push_at(offset_of_next_chunk, &next_chunk)?; // 可分块乱序
let header = parser.finish(Some(file_len));
println!("{}", to_json(&header, true));
# Ok::<(), ncstream::ParseError>(())
```

顺序输入可直接 `push(bytes)`。乱序块使用 `push_at(absolute_offset, bytes)`；
重叠字节必须一致，冲突会返回 `chunk_conflict` 和首个冲突位置。

## 性能与状态上界

解析器使用有界连续重组窗口（320 KiB）和有界乱序窗口（160 KiB）；属性值只
跳过并记录范围，不缓存。普通头区状态远小于 512 KiB，`--stats` 输出实际
`peak_state`。200 MiB 级数据尾不会进入解析状态。

参考测量（本机 tmpfs，256 MiB 文件，1 MiB 读块）：

```text
{"bytes":268435456,"seconds":0.219,"mib_per_second":1168.3,"header_end":32}
```

吞吐随存储介质变化；`bench` 测量完整文件顺序读取，头区解析在首次完成时
停止，其后只计读取字节。

## 验证覆盖

`tests/parser.rs` 覆盖完整头区与所有逐字节切分等价、逆序分块等价、每一字节
尾部截断、空记录、重复维度 ID、未知属性类型、未知维度、非法负值、属性归属
与顺序、CDF-2 64 位偏移、单一短记录变量无填充、精确 `begin` 变化检测，以及
1 MiB 属性值和 200 MiB 尾数据的低于 512 KiB 状态上界。
