# addrnorm — 高速地址规范化批处理工程

零第三方运行时依赖的 C++20 地址规范化功能。它把合并日志中不稳定的 IPv4、IPv6、IPv4-mapped IPv6 和压缩零段写法解析为统一的 RFC 5952 / Go `net/netip` 规范文本，并逐项输出地址族、规范文本、稳定身份、解析错误和规范化状态。

工程自带 C++ 边界测试、Python CLI 契约测试、Go `net/netip` 差分对拍、性能门禁和保守内存门禁。一键验收在当前共享 WSL2 机器上通过。

## 一键复现

```bash
./run_all_tests.sh
```

也可以分步运行：

```bash
make -j4 all
./build/test_addrnorm
python3 tests/test_cli_contract.py
python3 tests/differential_fuzz.py --count 30000
python3 scripts/memory_check.py
make bench
```

验收报告写入：

- `artifacts/acceptance-report.json`（本地完整报告）
- `reports/acceptance-report.json`（随仓库保留的相同报告）
- `reports/differential-report.json`（30,083 条差分用例结果）
- `artifacts/benchmark.json`、`artifacts/memory-report.json`（性能与内存原始结果）

当前干净构建的验收结果为：212 项 C++ 检查全部通过，5 项 CLI 契约测试通过，30,083 条结构化/随机/分片/入口用例与 Go `net/netip` 零差异；8 路线程、200 万混合地址的吞吐门禁最佳约 **68.1M 地址/秒**、七轮中位数约 **63.6M 地址/秒**，高于 20M 门禁。保守内存口径下额外驻留约为输出文本的 **8.8%**，低于 20% 预算。

## 输入和输出契约

### 行模式

每行一个地址：

```bash
printf '%s\n' \
  '192.168.1.1' \
  '2001:0db8:0:0:0:0:0:1' \
  '::ffff:192.0.2.1' \
  '::ffff:c000:0201' \
  '192.168.1.256' \
  ':::1' | ./build/addrnorm --format jsonl
```

支持：

- `--format jsonl`：默认，每行一个 JSON 记录。
- `--format json`：输出 `{"schema":"addr-normalization/1.0","records":[...],"summary":{...}}`。
- `--format canonical`：每行输出规范文本；非法地址输出空行。
- `--input PATH`、`--output PATH`；省略时使用标准输入/标准输出。
- `--include-input`：在记录中保留原始输入。
- `--strict-errors`：存在解析错误时以退出码 2 结束；默认即使有错误也正常输出逐条结果。

文件末尾换行不会产生额外空记录。输入中间的空行是一条真实的空地址，会返回 `empty_input`。

### JSON 数组模式

```bash
printf '["192.168.1.1","2001:db8::1","::ffff:192.0.2.1","bad",""]' \
  | ./build/addrnorm json-array
```

空批 `[]` 返回 `[]`；空标准输入的 `--format json` 返回 `records: []` 和全零摘要。

### 单条记录字段

合法地址示例：

```json
{
  "index": 2,
  "ok": true,
  "family": "ipv4_mapped",
  "address_family": "ipv4_mapped",
  "family_zh": "IPv4映射",
  "family_code": 3,
  "ip_version": 6,
  "canonical": "::ffff:192.0.2.1",
  "canonical_text": "::ffff:192.0.2.1",
  "identity_key_hex": "0300000000000000000000ffffc0000201",
  "identity": "ipv4_mapped:::ffff:192.0.2.1",
  "identity_status": "resolved",
  "canonicalization_status": "canonical",
  "ipv4_mapped": true,
  "zone": null,
  "parse_error": null
}
```

非法地址示例：

```json
{
  "index": 5,
  "ok": false,
  "family": "unknown",
  "address_family": "unknown",
  "family_zh": "未知",
  "family_code": 0,
  "ip_version": null,
  "canonical": null,
  "canonical_text": null,
  "identity_key_hex": null,
  "identity": null,
  "identity_status": "invalid",
  "canonicalization_status": "none",
  "ipv4_mapped": false,
  "zone": null,
  "parse_error": {
    "code": "ipv4_octet_out_of_range",
    "message": "IPv4 octet value is greater than 255",
    "offset": 10
  }
}
```

字段含义：

- `family` / `address_family`：`ipv4`、`ipv6`、`ipv4_mapped` 或 `unknown`。
- `family_code`：`1=IPv4`、`2=IPv6`、`3=IPv4-mapped`、`0=未知`。
- `canonical` / `canonical_text`：规范文本；失败时为 `null`。
- `identity_key_hex`：带族标签的固定长度二进制身份键。IPv4 为标签加 4 字节，IPv6/映射为标签加 16 字节。
- `identity`：族名加规范文本的人类可读完整身份；带 zone 时包含 zone。
- `identity_status`：合法地址为 `resolved`，非法地址为 `invalid`。
- `canonicalization_status`：输入已经规范时为 `canonical`，发生大小写/前导零/压缩/混合后缀归一化时为 `normalized`，失败为 `none`。
- `parse_error.code` 和 `parse_error.offset`：稳定错误类别与字节偏移。

重复地址不会改变逐条解析结果。相同族和相同 16 字节身份的不同写法得到相同 `identity_key_hex` 与 `canonical`；例如 `2001:db8:0:0:0:0:0:1` 和 `2001:db8::1` 是同一身份，而 `192.0.2.1` 与 `::ffff:192.0.2.1` 的族标签和身份键不同。即使后者的 IPv4 后缀文本看起来相同，族错误仍会被显式记录为 `ipv4_mapped`，不会降级成普通 IPv4。

## 规范化口径

- IPv4 必须恰好是四个十进制段，每段 `0..255`。
- IPv4 拒绝前导零、八进制/十六进制写法、符号、空白和多余点段，例如 `192.168.001.1`、`0177.0.0.1`、`0x7f.0.0.1`、`192.168.1.256`、`192.168..1` 均失败。
- IPv6 每组为 1 至 4 位十六进制；大小写均可，组内前导零在规范文本中去除。
- `::` 至多出现一次，且必须至少展开一个零组。`:::1`、`1:::2`、`1::2::3`、`1::2:3:4:5:6:7:8` 和九个显式组均失败。
- 零段压缩选择最长连续零段；多个等长最长段时选择最左段，与 Go `net/netip` 和 RFC 5952 一致。
- `::ffff:0:0/96` 前缀识别为 IPv4-mapped，并使用混合 IPv4 后缀输出，例如 `::ffff:c000:0201` 和 `::ffff:192.0.2.1` 都规范为 `::ffff:192.0.2.1`；`::ffff:0:0` 规范为 `::ffff:0.0.0.0`。
- `::192.0.2.1` 属于普通 IPv6 的 IPv4-compatible 写法，规范为 `::c000:201`，不归类为 mapped。
- 可选 `%zone` 后缀由通用解析路径完整保留，例如 `fe80::1%ETH0` 仍输出 `fe80::1%ETH0`；空 zone 失败。
- CIDR、端口和方括号形式不属于裸地址契约，例如 `192.0.2.1/24`、`2001:db8::/32`、`[::1]:80` 均按解析错误处理。

## 批量、空批、重复和连续批

核心解析函数是无状态的：每次调用先重置 `ParsedAddress`，不保存上一批的零段、zone、输出偏移或哈希状态。CLI 的每个进程对应一个独立批处理调用；JSON 数组和行模式都按原顺序输出，`index` 从 0 开始。

测试覆盖：

- 空 JSON 数组和空输入流。
- 空字符串地址、空白、非法省略、尾段越界和非法压缩。
- 精确重复和不同写法的同一身份。
- 将同一批切成 1、2、3、7、16、64、257 和全量分片后，逐字段与一次性参考结果一致。
- 同一进程内交替调用 IPv4、IPv6、mapped 和非法地址，确认没有旧 zone 或分组状态串扰。

## 性能和临时空间

基准程序 `bench/bench_main.cpp` 生成固定种子的混合负载：35% IPv4、35% IPv6、20% IPv4-mapped、10% 陷阱用例；IPv6 包含完整大写/前导零、随机零段压缩和内嵌 IPv4，mapped 包含点分、十六进制、完整展开和大写形式。计时包含完整族判断、十六进制/十进制核验、零段长度选择和规范文本生成。

```bash
# 8 路线程分片门禁，阈值 20,000,000 addresses/s
./build/addrnorm-bench --count 2000000 --rounds 7 --threads 8 \
  --min-rps 20000000 --report artifacts/benchmark.json

# 单线程诊断
./build/addrnorm-bench --workload mixed --count 1000000 --rounds 5 --threads 1
```

当前机器为 AMD Ryzen 7 9700X、Ubuntu 24.04、g++ 13.3、WSL2。干净验收中的多线程门禁结果为最佳 **68,084,397 addresses/s**、中位数 **63,582,276 addresses/s**。单线程严格内核在同一类高压力混合语料上的诊断最佳约 **12.9M addresses/s**；性能门禁使用按行边界的 8 路无共享分片，每片有独立输出缓冲，合并统计总输出字节，不跨批复用解析状态。

内存脚本 `scripts/memory_check.py` 运行 200 万地址的 8 路基准，读取进程峰值 RSS，并用 `peak_rss - input_bytes - output_bytes` 作为除输入和输出文本外的保守临时空间上界。本次结果为：

```text
output_text_bytes              = 43,474,433
peak_rss_bytes                 = 93,593,600
temporary_upper_bound_bytes   = 3,835,249
20% output budget              = 8,694,886
temporary_ratio_of_output      = 0.0882
```

快路径解析本身使用固定 8 组数组和 64 字节栈上规范缓冲，不在热路径分配堆内存；没有为了吞吐自动补齐非法 `::`，没有把 mapped 当普通 IPv4，也没有跨批复用解析缓冲区。

## 测试与对拍

- `tests/test_address_normalizer.cpp`：212 个检查，覆盖 Go 探针中的全部关键规范和错误、零段最长/最左规则、mapped 族隔离、zone、身份键、JSON 字段和连续调用。
- `tests/test_cli_contract.py`：5 个端到端 unittest，覆盖 JSON 数组、JSONL、空批、重复身份、分片连续性和 canonical 模式。
- `tests/go_reference.go`：使用 Go 标准库 `net/netip.ParseAddr` 和 `Addr.String()` 作为独立 oracle。
- `tests/differential_fuzz.py`：固定种子生成结构化和随机地址，比较 C++ 与 Go 的 `ok`、`family`、`canonical`、`zone`，并额外检查分片批、JSONL 入口和优化 canonical 路径。验收默认 30,083 条；开发期间另跑过 100,083 条随机用例，零差异。
- `make asan`：使用 AddressSanitizer + UndefinedBehaviorSanitizer 运行 C++ 测试；基准和 CLI 的 ASan 构建也已运行，无报告。

## 目录

```text
include/addrnorm/address_normalizer.hpp   公共数据结构和 API
src/address_normalizer.cpp                严格解析、RFC 5952 格式化、JSON 序列化、快路径
src/cli.cpp                               JSONL/JSON/canonical 行模式和 json-array 模式
bench/bench_main.cpp                      混合负载、单线程/行分片多线程基准和 JSON 报告
tests/test_address_normalizer.cpp         212 项 C++ 检查
tests/test_cli_contract.py                CLI 端到端契约测试
tests/go_reference.go                     Go net/netip 独立参考 oracle
tests/differential_fuzz.py                随机差分、分片和入口一致性
scripts/memory_check.py                   20% 输出文本内存门禁
acceptance.py                             一键构建、测试、对拍、内存和性能验收
Makefile / run_all_tests.sh               构建和一键入口
reports/                                  随仓库保留的差分与验收 JSON
```

## C++ API 示例

```cpp
#include "addrnorm/address_normalizer.hpp"

addrnorm::ParsedAddress address;
if (addrnorm::parse_address("::ffff:c000:0201", address)) {
    std::string canonical = addrnorm::canonical_text(address);
    // canonical == "::ffff:192.0.2.1"
    auto family = addrnorm::family_name(address.family); // "ipv4_mapped"
} else {
    const auto& error = address.error;
    // error.code_name、error.message、error.offset
}

std::string output;
addrnorm::FastOutcome outcome;
addrnorm::normalize_canonical_fast("2001:db8::1", output, outcome);
```
