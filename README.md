# dlc — 域名标签编码与还原审计组件

`dlc` 是从零实现的 C11 域名标签编解码与批量边界审计工具。核心实现 RFC 3492
Punycode 和 `xn--` ACE 标签，同时为每个标签保留 ASCII 文本、原始码点、字节与码点
消耗范围、标签序号、非法位置、空输入状态和严格回环结果。

工程只依赖 C 标准库和 POSIX pthread，验收脚本使用 Python 3 标准库。当前验证环境为
Ubuntu 24.04、Python 3.12.3、GCC 13.3、AMD Ryzen 7 9700X、16 个逻辑 CPU。

## 解决的问题

批量转换后的域名可能丢失点号边界，使相邻标签串写。损坏标签如果只返回一个字符串，
也无法恢复它在原批次中的码点范围和首个错误位置。`dlc` 把每个标签作为独立记录处理。

- 点号、换行和显式批次边界不会被解析器跨项复用。
- 非法 UTF-8、畸形 Punycode、非规范 ACE、超长标签和空标签都会生成诊断记录。
- 一个标签失败后，扫描继续处理后续标签和尾部标签。
- 编码结果必须能解码回同一组码点。
- 解码结果必须重新规范编码并与输入 ASCII 逐字节一致。
- 连续调用、分块、重复域名和交叉批次使用同一套无全局解析状态的路径。

## 快速开始

```bash
make all
./build/dlc encode --mode labels --format jsonl < examples/quickstart-labels.txt
./build/dlc decode --mode labels --format jsonl < examples/quickstart-labels.ace.txt
./build/dlc encode --mode domains --policy dns --format json \
  < examples/quickstart-domains.txt > /tmp/domains.json
```

一键完整验收会清理重建、运行 C 单元测试、5,044 个 Python 差分标签、12 项 CLI 契约、
800 万标签性能门和 3% 内存门。

```bash
./run_acceptance.sh
```

主要报告写入

- [artifacts/acceptance-report.json](artifacts/acceptance-report.json)
- [artifacts/benchmark-report.json](artifacts/benchmark-report.json)（8 worker 正式门）
- [artifacts/benchmark-serial.json](artifacts/benchmark-serial.json)（单线程参考）
- [artifacts/memory-report.json](artifacts/memory-report.json)
- [artifacts/differential-report.json](artifacts/differential-report.json)
- [artifacts/cli-contract-report.json](artifacts/cli-contract-report.json)

## 输入模式

### `labels`

每行是一个独立标签，`label_index` 等于该行在批次中的零基序号。行尾的最后一个换行只
结束当前行，不会制造一个额外空标签。文件中的空行是真实空标签。

```text
中国
Aé
Case-Émoji-😀
```

### `domains`

每行是一个域名，ASCII `.` U+002E 是标签边界。`item_index` 是域名行号，
`label_index` 在每个域名内从零开始。前导点、连续点和尾点都会产生空标签记录。
尾点后的终端空标签范围是 `[line_end, line_end)`，不会被吞掉。

```text
中国.Example.COM
mail.例え.jp
a-b.c-d.org
```

JSON 输入可由调用方拆成每行一个标签或域名后使用 CLI。C API 也接受调用方提供的
字节缓冲和回调，适合直接嵌入批处理管线。

## 输出契约

`--format jsonl` 每行是一条标签记录。`--format json` 输出一个批次信封，其中
`records` 包含相同记录，`summary` 包含计数和首个错误。

每条记录包含题目要求的字段。

| 字段 | 含义 |
| --- | --- |
| `ascii_text` | 编码方向的 ACE/ASCII 结果。解码方向为输入 ASCII 标签，规范结果另见 `canonical_ascii_text` |
| `original_codepoints` | 编码方向为输入 Unicode 码点。解码方向为还原出的码点 |
| `consumed_range` | `{start_byte, end_byte, start_codepoint, end_codepoint, unit}`，偏移基于完整批次输入 |
| `label_index` | 标签序号。`labels` 模式等于行号，`domains` 模式等于域名内序号 |
| `illegal_position` | 合法时为 `null`。非法时给出标签内字节偏移、码点序号、错误码和说明 |
| `empty_input` | 当前标签为空时为 `true`。顶层 `empty_input` 表示零字节空批次 |
| `roundtrip_verified` | 强制回环和尾核验是否通过 |
| `canonical_ascii_text` | 解码后的规范 ASCII 身份，用于和输入比较 |
| `status` / `error` | `valid` 或 `invalid`，错误码与消息 |
| `dns_valid` | 是否满足轻量 DNS 线标签约束 |

示例记录来自
[examples/quickstart-labels.json](examples/quickstart-labels.json)。

```json
{
  "schema": "domain-label-codec/record/v1",
  "mode": "encode",
  "label_index": 0,
  "item_index": 0,
  "status": "valid",
  "empty_input": false,
  "input": "中国",
  "ascii_text": "xn--fiqs8s",
  "original_codepoints": [20013, 22269],
  "codepoint_count": 2,
  "consumed_range": {
    "start_byte": 0,
    "end_byte": 6,
    "start_codepoint": 0,
    "end_codepoint": 2,
    "unit": "utf8_byte"
  },
  "illegal_position": null,
  "roundtrip_verified": true,
  "canonical_ascii_text": "xn--fiqs8s"
}
```

CLI 退出码为 0 表示批次全部标签有效。退出码 2 表示批次已处理但存在非法标签，JSON
诊断仍完整输出。退出码 1 表示参数、IO 或内部错误。空输入批次返回 0，并输出
`empty_input: true` 和空记录数组。

## 编码策略

默认 `--policy identity` 是身份保持的 Punycode 模式。

- 纯 ASCII 标签原样保留，因此 `ABC` 不会被改成 `abc`。
- 含非 ASCII 码点时输出 `xn--` 前缀加 RFC 3492 Punycode。
- 大写 ASCII 基本码点和原始码点顺序保持不变，例如 `Aé -> xn--A-bga`。
- 已知向量包括 `中国 -> xn--fiqs8s`、`例え -> xn--r8jz45g`、`😀 -> xn--e28h`。

`--policy dns` 在此基础上强制线标签边界。

- 标签不能为空。
- 不允许点分隔符、空白和 C0/C1 控制字符。
- 编码后的 ASCII 标签不得超过 63 个字节。
- 63 字节标签接受，64 字节标签返回 `dlc_too_long`。

本组件实现的是严格 Punycode 身份编解码和 DNS 线长度/字符边界审计，不内置完整
IDNA2003 Nameprep 或 UTS#46 映射表。需要 NFKC、大小写折叠、兼容性映射或
IDNA 禁止表策略时，应在本组件之外使用完整 IDNA 库做规范化，再把规范化后的标签
交给本组件做可逆编码和范围审计。默认身份模式正是为了保留题目要求的原始码点。

## 严格核验与错误暴露

编码路径先严格解码 UTF-8，再生成 Punycode。随后解码生成的 ACE，比较码点数量和
每个码点，并要求 Punycode 解码器消费完整变量整数序列。

解码路径执行更强的尾部身份核验。它解码 Punycode，写入 UTF-8，再用同一确定性编码器
生成规范 ACE，并比较完整输入。以下情况不会被宽松接受。

- 非法 UTF-8、截断多字节序列、孤立代理码点和超过 `U+10FFFF`。
- Punycode 数字中的非法字符、截断整数、溢出或越界码点。
- `XN--` 混合大小写 ACE 前缀。
- Punycode 大写扩展数字、非最短或非规范编码导致的重编码不一致。
- 解码后无法重新得到输入的 ACE 标签。
- DNS 策略下的空标签、非法控制字符和超过 63 字节。

错误记录仍保留已解码前缀码点、精确字节范围和 `source_hex`。例如输入
`caf\xc3` 会报告前三个合法码点 `[99, 97, 102]`，并把非法位置定在字节 3。

## 性能与内存

正式性能命令使用 8 个线程，按换行边界切分 800 万个标签。每个线程拥有独立
`dlc_scratch_t`，扫描器没有跨标签游标，线程边界永远落在行首。计时路径包含
UTF-8 解码、Punycode、回环/规范尾部核验和诊断字段访问，不包含文件 IO 或 JSON
序列化。

最终 `artifacts/benchmark-report.json` 的五轮中位结果如下，单位为标签/秒。

| 工作负载 | 编码中位 | 解码中位 |
| --- | ---: | ---: |
| `short_ascii` | 152,819,118 | 182,807,219 |
| `international_mixed` | 41,194,976 | 42,055,587 |
| `case_emoji` | 48,355,175 | 41,553,374 |
| `boundary63` | 54,460,143 | 67,070,245 |

单线程 `artifacts/benchmark-serial.json` 中最慢模式为国际混合解码，五轮中位
8,388,127 标签/秒，仍高于 8,000,000 门槛。

批量扫描热路径不进行逐标签堆分配。每个工作线程的固定 scratch 为 65,552 字节，
8 线程估计辅助空间 524,416 字节。内存报告计算的最坏辅助空间占输入加输出总量比例为
0.312152%，低于 3% 契约。基准进程的 RSS 主要来自测试生成的输入和编码夹具缓冲。

## C API

公共头文件是 [include/dlc.h](include/dlc.h)，核心实现位于
[src/dlc_core.c](src/dlc_core.c)、[src/dlc_label.c](src/dlc_label.c) 和
[src/dlc_batch.c](src/dlc_batch.c)。

```c
dlc_label_info_t info;
uint8_t ascii[DLC_MAX_ASCII_OUTPUT];
uint32_t codepoints[DLC_MAX_LABEL_CODEPOINTS];
size_t ascii_len = 0;
size_t cp_count = 0;

int rc = dlc_encode_label(
    (const uint8_t *)"中国", 6, 0, 0, 0,
    DLC_POLICY_IDENTITY,
    ascii, sizeof(ascii), &ascii_len,
    codepoints, DLC_MAX_LABEL_CODEPOINTS, &cp_count, &info);

dlc_scan_labels_lines(input, input_len, DLC_MODE_ENCODE,
                      DLC_POLICY_IDENTITY, callback, user_data, &summary);
```

`make lib` 会生成 `build/libdlc.so`。CLI、C 测试和基准都直接编译同一组核心源文件，
避免测试实现和交付实现分叉。

## 测试

```bash
make c-test
python3 tests/differential.py
python3 tests/cli_contract.py
python3 tests/memory_check.py
```

差分测试使用 Python 标准库 `encodings.punycode` 作为独立 oracle，覆盖 5,044 个
边界和随机标签，包括 ASCII 大小写、1 到 63/64 DNS 边界、1,000 ASCII 和 500 CJK
超长身份标签、中日韩、希腊、西里尔、
阿拉伯、希伯来、天城文、emoji、补充平面码点和随机脚本。分块测试把 1,204 个标签
切成 17 个随机大小批次，并交替运行 A/B/A 批次验证无状态泄漏。

C 测试覆盖已知 Punycode 向量、错误偏移、DNS 63/64 边界、空输入、点分隔范围、
尾标签和重复调用。CLI 契约测试验证必需 JSON 字段、文件输入输出、JSONL 还原、
退出码和未知参数拒绝。

## 目录

```text
include/dlc.h              公共 C ABI 和诊断结构
src/dlc_core.c             UTF-8 与 RFC 3492 Punycode
src/dlc_label.c            单标签编码、解码和强制回环核验
src/dlc_batch.c            行/域名边界扫描与线性范围映射
src/dlc_cli.c              JSON/JSONL 命令行
bench/dlc_bench.c          800 万标签串行/并行基准
tests/dlc_c_tests.c        C 单元和边界测试
tests/differential.py      Python Punycode 差分与批处理隔离
tests/cli_contract.py      CLI/JSON 契约
tests/memory_check.py      3% 辅助内存闸门
acceptance.py              一键验收和 JSON 报告
examples/                  可直接运行的输入和输出样例
artifacts/                 验收、性能、内存和差分证据
```
