# CIDR 前缀规则批量查询引擎

这是一个从零实现的 IPv4 CIDR 规则集合与批量查询工程。它针对频繁更新后的旧规则号残留、重叠前缀最长匹配顺序不稳定、尾规则漏查和错误输入中断整批等问题，提供原生 C++17 内核、严格 JSON/JSONL/文本协议、逐规则 Python 参考 oracle、原生差分测试和性能/内存闸门。

## 契约

每条规则包含：

- `id` 或 `rule_id`：规则身份，可以是字符串或整数。同一 `id` 的后续写入是更新，旧前缀和旧版本立即被新快照替换。
- `prefix`、`cidr` 或 `prefix_text`：严格 IPv4 CIDR，例如 `0.0.0.0/0`、`10.1.0.0/16`、`192.168.1.7/32`。主机位会被规范化为网络地址。
- `version` 或 `rule_version`：规则版本，默认 `1`。

每个查询返回：

- `status`：`matched`、`no_match` 或 `error`。
- 命中时返回 `rule_id`、`prefix_length`、`rule_version`。
- 非法查询返回结构化 `error.code` 和 `error.message`，不会中断同批其他查询。
- 顶层返回 `store_version` 和 `valid_rule_count`，分别表示当前规则快照代次和有效规则数。

最长前缀长度是唯一的主排序键。对于完全相同的 CIDR，确定性 tie-break 依次使用较高 `version`、较新的写入序号、稳定的规则表顺序。哈希遍历顺序、规则输入顺序和索引重建顺序都不会改变该选择。

非法规则进入 `rule_errors` 和 `errors`，不计入 `valid_rule_count`。空字符串前缀、缺失地址、非法长度、越界长度和非法 IPv4 都会给出具体错误码。空查询数组是合法批处理，返回空结果且不增加 `store_version`、不重建索引、不改变后续查询状态。

## 协议示例

一次性 JSON 批量请求：

```json
{
  "rules": [
    {"id": 100, "prefix": "0.0.0.0/0", "version": 1},
    {"id": 201, "prefix": "10.1.0.0/16", "version": 4}
  ],
  "updates": [
    {"op": "upsert", "rule": {"id": 201, "prefix": "10.1.0.0/16", "version": 6}},
    {"op": "delete", "id": 300}
  ],
  "queries": ["8.8.8.8", "10.1.9.9", ""]
}
```

运行：

```sh
./build/cidr-query batch --input examples/request.json --output examples/response.json
```

JSONL 连续更新流每行一个命令，内核在同一进程内保持状态。支持 `replace`、`upsert`、`update`、`delete`、`query`、`stats` 和 `reset`。示例见 [examples/stream.jsonl](examples/stream.jsonl)，输出见 [examples/stream-response.jsonl](examples/stream-response.jsonl)：

```sh
./build/cidr-query stream < examples/stream.jsonl > examples/stream-response.jsonl
```

也支持简单文本规则和查询文件。规则行格式为 `id prefix version`，可用空白、Tab 或逗号分隔，`#` 开头为注释：

```sh
./build/cidr-query text --rules examples/rules.txt --queries examples/queries.txt
```

完整输入输出样例位于 [examples/request.json](examples/request.json)、[examples/response.json](examples/response.json)、[examples/rules.txt](examples/rules.txt) 和 [examples/queries.txt](examples/queries.txt)。

## 实现与资源模型

内核使用两级紧凑索引：

1. 对 IPv4 高 16 位建立 65536 项直接表。每项保存 `/16` 及更短前缀的最优规则，以及低 16 位压缩树的根。
2. 长度大于 `/16` 的规则按高 16 位分组，在每组的低 16 位上使用路径压缩 Patricia/radix 树。节点只保存压缩键、深度、终端规则和两个子节点，固定为 16 字节。

规则更新先修改权威规则表，再构建新的不可变索引并替换当前索引。查询只读取当前索引，因此删除或更新后不会返回旧规则号。索引结构本身不保存查询历史；空查询不会触发任何写入或重建。

该结构的单次查询先做一次 `/16` 直接访问，再沿压缩树检查少量节点。基准计时覆盖胜者选择、前缀长度、规则版本和规则身份结果；JSON 解析和序列化由 CLI 单独承担，不计入 `cidr-bench` 的内核 QPS。

## 验证

一键构建、原生测试、差分测试、四形态 2000 万查询基准和内存闸门：

```sh
./run_all.sh
```

也可以分步运行：

```sh
make all
make native-test
make differential
make bench
python3 scripts/acceptance.py
```

Python 参考实现 [python/cidr_reference.py](python/cidr_reference.py) 对每个查询扫描全部有效规则，并按 `(prefix_length desc, version desc, sequence desc)` 选择。[tests/differential.py](tests/differential.py) 将 C++ CLI 的实际 JSON 输出与该 oracle 逐项比较，覆盖：

- `/0`、`/32`、主机位非零的 `/0`、空前缀、`/0` 缺地址、非法长度和非法八进制。
- 正序、逆序和随机插入下的重叠前缀最长匹配。
- 同 CIDR 重复规则的版本和写入顺序。
- 同 ID 更新、删除、删除不存在 ID、显式重新添加。
- JSONL 连续更新、空查询批、空批和更新后状态不变。
- 最后一条规则命中的尾部场景、5000 条规则尾部目标和 100000 查询大批。
- 12 组确定性随机 JSONL 状态序列和非法输入。

最近一次完整验收结果写入 [reports/acceptance-report.json](reports/acceptance-report.json)。原生 C++ 测试包含 96,067 项断言；差分测试包含 113,914 项身份、长度、版本和错误码比较，覆盖 19 个测试组。

## 性能与内存闸门

基准命令使用 200,000 条规则和 20,000,000 个查询，单线程运行：

```sh
./build/cidr-bench --rules 200000 --queries 20000000 --repeats 3 \
  --verify --mode mixed --require-qps 20000000 \
  --output reports/benchmark-report.json
```

验收还运行 `hosts`（全部 `/32`）、`duplicates`（大量同前缀重复版本）和 `tail`（最后一条 `/32` 为目标）三种形态。每个形态都要求中位数不低于每秒 2000 万查询，且 `index_bytes / rule_text_bytes <= 2.0`。机器为 Ubuntu 24.04、GCC 13.3、AMD Ryzen 7 9700X；共享负载下的实测值以 [reports/acceptance-report.json](reports/acceptance-report.json) 为准，当前结果远高于阈值，最高索引/规则文本比约 1.04。

最终验收复跑记录的单线程中位数如下：

| 场景 | 规则数 | 查询数 | 中位数 QPS | 索引字节 / 规则文本字节 |
| --- | ---: | ---: | ---: | ---: |
| mixed，多种前缀长度，3 次重复 | 200,000 | 20,000,000 | 66,833,669 | 0.5355 |
| hosts，全部 `/32` | 200,000 | 20,000,000 | 65,911,840 | 1.0375 |
| duplicates，33 个嵌套前缀上的大量重复规则 | 200,000 | 20,000,000 | 382,735,689 | 0.1071 |
| tail，最后一条 `/32` 为目标 | 200,000 | 20,000,000 | 68,708,543 | 0.5355 |

单独执行 `make bench` 的混合负载三次重复中位为 69,819,397 QPS。所有基准都启用了 20,000 项朴素参考核验，结果为通过。

## 目录

```text
include/cidr_rules.h       公共 C++ API 和数据结构
include/cidr_json.h        无第三方依赖的 JSON 值与解析器
src/cidr_rules.cpp         解析、版本化规则表、压缩索引和查询
src/cidr_json.cpp          JSON 解析与序列化
src/cli.cpp                batch / stream / text 命令行入口
src/bench.cpp              内核吞吐、内存比例和内置参考核验
python/cidr_reference.py   全量扫描精确参考 oracle
tests/test_cidr.cpp        原生边界、更新和随机差分测试
tests/differential.py      CLI 与 Python oracle 的端到端差分
scripts/acceptance.py      统一验收和报告生成
examples/                  请求、规则、查询和 JSONL 流样例
reports/                   可复现的测试与基准 JSON 报告
Makefile run_all.sh        构建和一键验证入口
```

Repository initialized for 20261212.
