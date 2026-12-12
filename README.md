# paired-binary-audit · 分片配对二元结果核对器

本项目面向“同一用户前后两次二元结果被拆分到多个乱序分片”的场景，提供从零实现的配对身份归并、重复提交核验、一致/不一致计数、方向判断、配对差值区间和首个异常身份输出。

实现包含三层：

- Python 标准库契约、CLI、独立 Decimal 高精度参考和随机对拍。
- C++17 身份索引热核，通过稳定 C ABI 暴露给 Python `ctypes`，并提供直接压测程序。
- 确定性冻结用例、分片置换测试、双后端 parity 和百万对性能门禁。

运行环境为 Python 3.10+，运行核心功能不需要第三方 Python 包。重建 C++ 热核需要 `g++`，当前验证环境为 Ubuntu 24.04、Python 3.12.3、g++ 13.3 和 16 逻辑 CPU。

## 一键验证

```bash
bash scripts/run_checks.sh
```

该脚本会构建 C++ 共享库和基准程序，运行 10 个 `unittest` 测试方法，执行 7 个冻结场景与 80 组随机对拍，再运行 `acceptance.py` 的完整门禁。验收报告写入 `artifacts/acceptance-report.json`，冻结明细写入 `artifacts/frozen-reference-report.json`。

也可以分步运行：

```bash
make native bench
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 -m paired_binary_audit.cli analyze \
  examples/shard-01.jsonl examples/shard-02.jsonl examples/shard-03.jsonl \
  --pretty --output artifacts/example-shards-report.json
```

## 输出契约

顶层报告直接包含题目要求的六个字段：

| 字段 | 含义 |
| --- | --- |
| `concordant_pairs` | 两侧二元结果相同的有效配对数，包含 `0/0` 与 `1/1` |
| `discordant_pairs` | 两侧二元结果不同的有效配对数，包含 `0→1` 与 `1→0` |
| `direction` | `stable`、`positive`、`negative`、`balanced` 或 `empty` |
| `interval` | 配对差值 `B-A` 的 95% Tango score 区间对象 |
| `valid_pairs` | 两侧均有唯一可信二元值的身份数，等于一致对加不一致对 |
| `first_anomaly_identity` | 按稳定身份排序后的首个异常身份，无异常时为 `null` |

完整报告还包含 `direction_sign`、`direction_label`、`counts`、`first_anomaly`、`anomalies`、`state`、`contract` 和 `schema_version`。

方向定义以 A 为前一次结果、B 为后一次结果：

- `a0_b1_increase` 表示 A=0、B=1，`K` 中贡献 `+1`，整体方向为 `positive`。
- `a1_b0_decrease` 表示 A=1、B=0，`K` 中贡献 `-1`，整体方向为 `negative`。
- 两个方向数量相等且存在不一致对时为 `balanced`。
- 没有不一致对时为 `stable`。
- 没有有效配对时为 `empty`。

## 区间公式

设四类配对计数为：

| 计数 | A | B |
| --- | --- | --- |
| `both_zero_pairs` | 0 | 0 |
| `both_one_pairs` | 1 | 1 |
| `a0_b1_increase` | 0 | 1 |
| `a1_b0_decrease` | 1 | 0 |

令：

```text
n = valid_pairs
m = a0_b1_increase + a1_b0_decrease
K = a0_b1_increase - a1_b0_decrease
Δ = K / n
```

主区间是配对比例差 `p_B - p_A` 的 Tango score 区间。代码使用得分反演方程：

```text
(K/n - δ)^2 = z^2 * ((m/n - δ^2) / n)
```

其闭式端点为：

```text
R = sqrt(n * (m/n - (K/n)^2) + z^2 * (m/n))
L = (K - zR) / (n + z^2)
U = (K + zR) / (n + z^2)
```

95% 置信水平使用 `z = 1.9599639845400542355245942126741556702975476101230`。Python 参考路径使用 90 位 `Decimal`，独立参考使用 100 位 `Decimal`，报告同时给出 float64 端点和高精度字符串。空配对返回 `interval: null`。

## 分片、重复与异常口径

输入支持长表事件和宽表配对。长表记录的核心形式是 `(identity, side, value)`，也支持 JSON/JSONL/CSV/TSV 映射。

常见身份字段包括 `identity`、`id`、`uid`、`user_id`、`user`、`pair_id`、`sample_id`。侧别支持 `A/0/before/pre/baseline/first/left` 与 `B/1/after/post/followup/second/right` 等别名。二元值支持 `0/1`、布尔值、`true/false`、`yes/no`、`pass/fail` 等确定性映射。

归并规则如下：

1. 状态按稳定身份保存，不保存原始分片顺序或全部原始记录。
2. 同一身份、同一侧别、同一值的重复提交只建立一个侧别位掩码；重复次数计入 `duplicate_side_records`，不会再次进入分母。
3. 同一身份、同一侧别出现不同二元值时，该身份标记为 `conflicting_duplicate`，不按到达顺序任选一条。
4. 只有一侧存在可用值时记为 `one_sided_missing_identities`，不补空值、不补零。
5. 完整且无冲突的 `0/1` 与 `1/0` 都是有效不一致对，全部保留。
6. 多个分片可以分别创建 `PairBinaryAuditor`，再通过 `merge` 合并。计数相加，侧别掩码按位 OR，因此分片顺序、文件参数顺序和记录打乱都不改变报告。
7. `first_anomaly_identity` 使用稳定字符串排序的最小身份，不依赖输入流中的第一次出现。

## 冻结场景结果

`tests/frozen_cases.py` 固化了题面点名的场景。验收脚本逐项与 `reference/high_precision_reference.py` 对拍。

| 场景 | 有效对 | 一致 | 不一致 | 方向 | 首个异常 | 95% 区间（float 近似） |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `all_concordant` | 3 | 3 | 0 | `stable` | `null` | `[0, 0]` |
| `all_discordant` | 4 | 0 | 4 | `positive` | `null` | `[0.020218327091, 1]` |
| `empty_pairs` | 0 | 0 | 0 | `empty` | `null` | `null` |
| `one_sided_missing` | 2 | 1 | 1 | `positive` | `u-003` | `[-0.350845214952, 0.693225442459]` |
| `duplicate_submissions` | 3 | 1 | 2 | `balanced` | `null` | `[-0.611826245354, 0.611826245354]` |
| `out_of_order_shards` | 8 | 4 | 4 | `balanced` | `u-009` | `[-0.402745307163, 0.402745307163]` |
| `conflicting_duplicate` | 0 | 0 | 0 | `empty` | `u-001` | `null` |

其中 `duplicate_submissions` 原始事件共 12 条，包含 6 条冗余侧别记录，但有效配对数严格为 3。`out_of_order_shards` 被拆成 3 个 JSONL 分片并循环交错分配，CLI 多文件合并结果与单趟规范结果一致。

## Python API

```python
from paired_binary_audit import analyze_records, analyze_shards

records = [
    {"identity": "u-001", "side": "before", "value": 0},
    {"identity": "u-001", "side": "after", "value": 1},
    {"identity": "u-002", "side": "before", "value": 1},
    {"identity": "u-002", "side": "after", "value": 0},
    {"identity": "u-003", "before": 0, "after": 0},
]

report = analyze_records(records)
print(report["valid_pairs"])          # 3
print(report["concordant_pairs"])     # 1
print(report["discordant_pairs"])     # 2
print(report["direction"])            # balanced
print(report["interval"]["lower"])    # Tango lower endpoint
print(report["first_anomaly_identity"])

merged = analyze_shards(shards)
```

需要增量写入时使用 `PairBinaryAuditor`，支持 `add_record`、`add_long_event`、`add_pair`、`add_shard` 和 `merge`。

## 命令行

```bash
# 多个文件按分片合并，文件顺序不影响结果
python3 -m paired_binary_audit.cli analyze shard-1.jsonl shard-2.jsonl --pretty

# CSV 或 TSV
python3 -m paired_binary_audit.cli analyze results.csv --output report.json

# 从标准输入读取
cat shard.jsonl | python3 -m paired_binary_audit.cli analyze -

# 内置小例子
python3 -m paired_binary_audit.cli demo --pretty
```

CLI 支持 JSONL、JSON 数组、`records/data/rows/items/observations/shards` 信封，以及带表头的 CSV/TSV。

## 性能与状态规模

C++ 热核使用 `std::unordered_map<std::string, IdentityState>`，每个稳定身份一个状态，侧别值用两位掩码保存。基准程序生成 1,000,000 个身份、2,000,000 条乱序侧别事件，直接调用同一 `pb_tally_records` ABI，包含字符串身份哈希、侧别和值核验、重复掩码、计数和首个异常选择。

干净重建后的最终 `acceptance.py` 在当前共享主机上的三轮中位结果为 **1,451,168 对/秒**，门禁为 1,000,000 对/秒，报告见 `artifacts/cpp-kernel-benchmark.json`。Python 长表参考路径用于正确性和可移植回退。

状态规模为 `O(U)`，其中 `U` 是观察到的稳定身份数。重复提交不会增加身份状态条目，也不会保存原始事件列表。

## 目录

```text
paired_binary_audit/
  core.py            # 规范化、Auditor、分片合并、报告契约
  interval.py        # Tango score 区间与 Decimal 高精度输出
  io.py              # JSON/JSONL/CSV/TSV 读取和事件展开
  cli.py             # analyze/demo 命令
  native.py          # ctypes 绑定与后端选择
  native/pb_core.cpp # C++17 身份索引热核
  native/pb_core.h   # 稳定 C ABI
bench/pb_bench.cpp   # C++ 百万对内核基准
reference/high_precision_reference.py
tests/frozen_cases.py
tests/test_contract.py
acceptance.py
benchmark.py
examples/shard-01.jsonl ... shard-03.jsonl
examples/sample.csv
Makefile
scripts/run_checks.sh
pyproject.toml
```

## 当前验证结果

- `python3 -m unittest discover -s tests -v`：10 个测试方法全部通过。
- `acceptance.py`：7 个冻结场景全部通过，Python 与 C++ 后端的计数、方向、首个异常和区间一致。
- 随机对拍：`test_randomized_matches_independent_reference` 对 80 组随机数据比较计数、异常、重复和方向。
- 分片测试：循环分片、片内洗牌、片序反转和全量逆序均得到完全相同的报告。
- C++ 基准门禁：干净重建后中位约 1.45M 对/秒，超过 1M 对/秒要求。
- 完整一键脚本 `bash scripts/run_checks.sh` 退出码为 0。
