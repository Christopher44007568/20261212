# 样本比例检查器 sample-proportion-audit

面向随机实验分批汇入场景的高性能样本比例核对工具。它把未知分组、空分组、重复用户、跨组冲突和乱序批次作为独立状态处理，输出各组计数、已知身份、比例与偏离方向、首例异常、批次状态和完整 JSON 契约。

## 交付内容

- `src/sample_proportion_audit.c`：C11 单进程流式引擎，包含自定义 JSON 解析、开放寻址用户表、分组表、批次状态、规范首例选择和 JSON 报告。
- `sample_proportion_check/`：Python 标准库精确参考实现与包入口。存在 `build/sample-proportion-audit` 时，`python -m sample_proportion_check` 自动使用原生引擎；否则使用 Python 参考路径。
- `tests/test_contract.py`：10 个契约测试方法，覆盖题面点名的全部边界和随机对拍。
- `tools/benchmark.py`：生成 200 万记录负载，执行 5 轮端到端基准和正确性检查。
- `scripts/run_checks.sh`：构建、运行契约测试并生成基准报告。
- `artifacts/benchmark-report.json`：本次环境的实测基准。

## 构建与验证

要求 GCC 或兼容 C11 编译器、Python 3.10+。运行时不需要第三方 Python 包。

```bash
make build
python3 -m unittest discover -s tests -v
python3 tools/benchmark.py --rounds 5

# 或一键执行
bash scripts/run_checks.sh
```

当前主机（AMD Ryzen 7 9700X，16 逻辑 CPU，Ubuntu 24.04，GCC 13.3）实测：

| 负载 | 中位吞吐 | 最佳吞吐 | 门槛 |
| --- | ---: | ---: | ---: |
| 200 万混合未知、空组、重复用户、12 批次 | 2,614,424 记录/秒 | 2,629,262 记录/秒 | 2,000,000 |
| 200 万全唯一、两个已知组 | 2,590,084 记录/秒 | 2,788,993 记录/秒 | 2,000,000 |

基准计时包含进程启动、文件读取、JSON 解析、精确用户身份核验、分组和批次状态增长、首例异常选择以及 JSON 报告写入。10 个契约测试全部通过；开发期间还使用独立 Python 参考对 250 组随机场景和 150 组随机 JSONL 做了逐字段对拍，并使用 ASan/UBSan 运行边界矩阵与 200 万行负载，未报告内存或未定义行为。

## 命令行

JSONL 模式每行一条记录，核心字段为 `user_id` 和 `group`，也接受 `userId`、`uid`、`group_id`、`experiment`、`arm`、`batch_id` 等常见别名。

```bash
./build/sample-proportion-audit audit-jsonl \
  --input records.jsonl \
  --known-groups control,treatment,variant_b \
  --expected control=1/3,treatment=1/3,variant_b=1/3 \
  --output report.json
```

场景模式读取包含 `known_groups`、`expected_proportions` 和 `batches` 的 JSON。每个批次可带 `batch_id`、`sequence` 和 `records`。

```bash
./build/sample-proportion-audit scenario \
  --input shuffled-scenario.json \
  --output scenario-report.json
```

支持 `--format json|text`，默认输出 JSON。`--expected` 同时接受 `1/3`、`0.5` 和百分比形式。

Python API：

```python
from sample_proportion_check.reference import analyze_scenario, analyze_jsonl

report = analyze_scenario(scenario)
report = analyze_jsonl(records, known_groups=["A", "B"], expected={"A": "1/2", "B": "1/2"})
```

## 核心口径

1. 同一非空 `user_id` 只建立一个稳定身份，并只计入其首次规范归属的分组。重复记录增加 `duplicate_record_count`，不会再次进入比例分母。
2. 同一用户在不同分组再次出现时记为 `conflicting_user_group`，保留首次归属，迟到记录不改写历史；批次状态变为 `accepted_with_conflicts`。
3. 空字符串或缺失分组保留为独立 `missing_group` 桶；非空但不在 `known_groups` 中的值保留为独立 `unknown_group` 桶。未知值不会补成 `default`，也不会合并到任何已知组或其他未知组。
4. 缺少用户身份的记录记为 `missing_user`，不进入用户计数和分组比例分母。
5. 有批次序号时，规范顺序为批次序号升序，同序号按到达次序稳定排列；无序号 JSONL 按文件到达顺序处理。首例异常按 `(批次序号, 记录位置, 到达次序)` 选择，因此批次数组乱序或记录重排不会丢失规范首例异常。
6. 每个配置的已知组都会出现在 `groups` 中，即使计数为 0。组输出按分组 ID 字节序排序，`known_identities` 也按稳定字典序输出。
7. `proportion_exact` 和 `known_share_exact` 保留原始计数分母，例如 `360000/1800000`。偏离量使用精确有理数约分，例如 `-2/15`；JSON 数值字段保留 12 位小数。
8. 批次输出包含到达名次、规范名次、记录数、新增用户数、重复数、同组重复数、冲突数、未知/缺失计数、异常数、状态、到达状态和批次首例异常。

## 输出摘要

顶层报告包含：

- `verdict`：`passed`、`anomaly_detected` 或 `integrity_failure`。
- `overall_direction`：`balanced`、`deviation_detected`、`mixed_with_unknown`、`identity_integrity_failure` 或 `empty`。
- `input_summary`：记录、解析、缺失身份、唯一用户、重复、冲突、分组和批次计数。
- `known_identities` 与 `expected_proportions`。
- `groups[]`：各组计数、精确比例、已知组内份额、期望比例、精确偏离、百分点偏离、方向、重复/冲突计数和组内首例异常。
- `batches[]`：每个批次的完整状态和批次首例异常。
- `first_anomaly`：全局规范首例异常。
- `anomaly_counts`、`batch_status_counts`、`invariants` 和 `first_parse_error`。

异常代码为 `duplicate_user`、`conflicting_user_group`、`unknown_group`、`missing_group` 和 `missing_user`。异常对象保留原始批次、序号、记录位置、行号、用户、当前分组、首次归属和既有位置，便于审计和定位。

## 测试与性能设计

C 热路径使用 mmap 读取、自定义 JSON 扫描、FNV 哈希和开放寻址表；用户表按输入记录规模一次性扩容，状态规模随不同用户和分组增长，不保存全部原始记录。分组和批次元数据使用 arena 与动态数组管理。

Python 参考实现使用标准库 `Fraction` 固定比例和偏离口径，测试直接比较 C CLI 与 Python 参考的完整报告，避免只检查总体比例而遗漏首例异常或批次状态。
