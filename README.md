# 暴露人群归因分数分片审计器

一个零第三方 Rust 依赖的流式审计组件，用于把交叉到达的暴露记录、事件记录、重复投递和分组版本合并为同一个体状态，再计算暴露/非暴露事件数、有效人群、归因分数、Katz 置信区间和重复身份。Python 标准库提供 80 位 Decimal 独立参考、冻结场景和端到端验收。

## 解决的问题

暴露人群与事件组可能来自不同分片，同一个人会在多个分片、多次重试或多个版本中出现。若直接累加原始记录，同一人可能同时进入暴露与非暴露侧，或在多个分组层重复计权，使风险比和归因分数偏高。

本组件以稳定的个人身份为唯一状态单元：

- 同一身份的重复记录只归并一次。
- 暴露、事件、分组和版本可以分条到达，组件按维度保存最新有效状态。
- 缺失分组保留为独立的 `__missing_group__` 层，不删除、不并入默认组。
- 零事件层保留真实的 `0`，不补默认事件、不插入连续性修正。
- 每个人只属于一个规范化分组，不会跨层计权。
- 最终计数、有效人群、分数、区间和重复身份一起输出；验收同时核对分数和有效人群。

## 输入格式

CLI 接受 JSONL，每行一个扁平 JSON 对象；也接受顶层 JSON 数组。多个 `--input` 会按参数顺序进入同一个审计器。记录顺序不影响最终规范化计数，版本号用于处理乱序和旧版本更新。

规范字段如下，同时支持常见别名。

| 含义 | 首选字段 | 支持别名 |
| --- | --- | --- |
| 个人身份 | `person_id` | `individual_id`, `individual`, `identity`, `subject_id`, `member_id`, `patient_id`, `user_id`, `uid`, `person`, `id` |
| 分组/层 | `group` | `group_id`, `stratum`, `cohort`, `segment`, `site`, `ward`, `organization`, `event_group`, `event_group_id`, `study_group` |
| 分组版本 | `group_version` | `group_revision`, `group_version_id`, `group_updated_at`, `group_version_token` |
| 暴露状态 | `exposed` | `is_exposed`, `has_exposure`, `exposure`, `exposure_status`, `treated`, `treatment`, `arm`, `is_treated`, `intervention` |
| 暴露类别 | `exposure_category` | `exposure_class`, `exposure_level`, `exposure_name`, `exposure_group`, `exposure_cohort`, `exposure_label` |
| 暴露版本 | `exposure_version` | `exposure_revision`, `exposure_updated_at`, `exposure_version_id` |
| 事件状态 | `event` | `has_event`, `event_occurred`, `event_status`, `outcome`, `label`, `y`, `case`, `event_indicator`, `occurred` |
| 事件版本 | `event_version` | `outcome_version`, `event_revision`, `event_updated_at`, `outcome_updated_at` |
| 记录版本 | `version` | `record_version`, `revision`, `updated_at`, `update_time`, `sequence`, `seq` |

二值字段接受 JSON 布尔值、`0/1`、`true/false`、`yes/no`、`y/n`、`positive/negative`、`event/no_event` 等常见标记。`exposure_category` 为 `exposed`、`treated`、`control`、`reference`、`placebo` 等类别时也会规范化为二值暴露；无法分类的类别保留在 `exposure_categories` 中，不会被强行当成暴露或非暴露。

分组值可以是字符串、数字或布尔值。`null`、空字符串和纯空白分组均视为缺失分组。

## 统计口径

对每个规范化个人，要求同时具有已知暴露状态和已知事件状态才进入 2×2 有效表。缺失暴露或事件的身份计入 `counts.unresolved_exposure_identities` 或 `counts.unresolved_event_identities`，不会被补成 0。

总体与每个分组使用相同定义：

| 单元格 | 含义 |
| --- | --- |
| `a = exposed_event_count` | 暴露且发生事件的唯一人数 |
| `b = exposed_non_event_count` | 暴露且未发生事件的唯一人数 |
| `c = unexposed_event_count` | 非暴露且发生事件的唯一人数 |
| `d = unexposed_non_event_count` | 非暴露且未发生事件的唯一人数 |
| `n1 = exposed_population = a + b` | 暴露有效人群 |
| `n0 = unexposed_population = c + d` | 非暴露有效人群 |
| `N = valid_population = n1 + n0` | 有效人群 |

风险比和暴露人群归因分数为：

```text
R1 = a / n1
R0 = c / n0
RR = R1 / R0
AF_exposed = 1 - R0 / R1 = 1 - c * n1 / (a * n0)
```

区间使用 Katz 对数风险比法，默认置信水平 0.95，也支持 `0.90` 和 `0.99`：

```text
SE(log RR) = sqrt(1/a - 1/n1 + 1/c - 1/n0)
log RR CI  = log(RR) ± z * SE
AF CI      = [1 - exp(-logRR_upper), 1 - exp(-logRR_lower)]
```

报告同时给出观测总体归因分数 `PAF = 1 - c*N/(n0*(a+c))`，以及用同一 RR 区间和观测暴露率转换的 PAF 区间。主字段 `attributable_fraction` 是暴露人群归因分数。

### 边界状态

边界输入返回明确状态，而不是伪造数值：

- `empty`：没有有效个人。
- `zero_exposed_population`：`n1 = 0`，例如零暴露。
- `all_exposed`：`n0 = 0`，例如全暴露、没有非暴露参照。
- `zero_events`：`a = c = 0`。
- `zero_exposed_events`：`a = 0` 且 `c > 0`。
- `zero_unexposed_events`：`c = 0` 且 `a > 0`。
- `estimable`：`a > 0` 且 `c > 0`，Katz 区间可计算。

零事件单元格会使 Katz 方差中的 `1/a` 或 `1/c` 无定义，因此区间返回 `null` 和 `interval.status = "interval_not_estimable"`。程序不会加入 0.5 连续性修正，也不会把零事件层改成默认事件。`c = 0, a > 0` 时点估计可为 `1`，但区间仍明确标记为不可用。

## 输出

CLI 将报告写到 `--output`，未指定时输出到标准输出。使用 `--compact` 输出单行 JSON；默认输出格式化 JSON。

顶层关键字段：

```json
{
  "schema": "attributable-fraction-audit/1",
  "status": "estimable",
  "confidence": 0.95,
  "exposed_event_count": 3,
  "unexposed_event_count": 3,
  "exposed_population": 4,
  "unexposed_population": 5,
  "valid_population": 9,
  "attributable_fraction": 0.2,
  "interval": {
    "method": "katz_log_risk_ratio",
    "status": "estimable",
    "point": 0.2,
    "lower": -0.9921,
    "upper": 0.6787
  },
  "counts": {
    "input_records": 12,
    "unique_persons": 9,
    "valid_persons": 9,
    "duplicate_identity_count": 3,
    "duplicate_record_count": 3,
    "group_count": 3,
    "missing_group_count": 1
  },
  "groups": [],
  "duplicate_identities": [],
  "anomalies": {}
}
```

`groups` 按“已知分组在前、缺失分组在最后，组名排序”输出，每个组包含完整 2×2 表、区间、重复身份和冲突身份。`duplicate_identities` 列出所有出现多于一次的个人身份，以及 `record_count`、额外观测数、版本陈旧数、同版本冲突数、规范化分组和最终暴露/事件状态。

`counts.duplicate_record_count` 是重复身份相对首次出现的额外观测数，因此同一人的暴露分片和事件分片也会被计为多条到达记录；是否重复计入统计由身份状态机保证，而不是由原始行数决定。`verification` 记录身份检查、分组/暴露/事件版本检查、陈旧更新和同版本冲突数量，性能基准包含这些核验成本。

## 快速开始

构建 release 二进制：

```bash
export PATH="$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH"
cargo build --release
```

合并两个乱序分片并输出报告：

```bash
./target/release/attributable-audit estimate \
  --input examples/shard-001.jsonl \
  --input examples/shard-002.jsonl \
  --confidence 0.95 \
  --output examples/example-report.json
```

也可以通过标准输入：

```bash
cat shard-*.jsonl | ./target/release/attributable-audit estimate --output report.json
```

运行 Rust 内置流式基准：

```bash
./target/release/attributable-audit bench \
  --records 1200000 \
  --rounds 5 \
  --output artifacts/benchmark-rust-bench.json
```

## 验证与性能

一键执行格式化检查、Clippy（拒绝警告）、Rust 测试、Python 契约测试和完整验收：

```bash
bash run_all_tests.sh
```

只运行 Python 契约测试：

```bash
python3 -m unittest discover -s tests -v
```

运行独立 Decimal 参考、6 个冻结场景、40 组随机分片和性能门限：

```bash
python3 acceptance.py
```

验收报告写入 `artifacts/acceptance-report.json`，并复制到 [reports/acceptance-report.json](reports/acceptance-report.json)；基准报告写入 `artifacts/benchmark-report.json`，并复制到 [reports/benchmark-report.json](reports/benchmark-report.json)。最近一次完整验收结果为 `18/18` 项检查通过，覆盖：

- 空输入、零暴露、零事件、全暴露。
- 缺失分组、重复个体、交叉分片和乱序版本。
- Rust 流式结果与 80 位 Decimal 整批参考逐字段一致。
- 40 组随机分片在不同分片数和文件顺序下与参考一致。
- 分组计数之和等于总体有效人群和事件数。
- 缺失分组层保留，零事件层不补默认值。
- 120 万记录端到端吞吐门限。

性能基准使用 1,200,000 条 JSONL 记录、20,000 个重复身份（每人约 60 条到达记录）、32 个真实分组，包含 JSONL 快速扫描、身份和分组版本核验、去重、状态更新、重复身份报告序列化及文件写入。最近一次带预热的五轮基准中位数为 **2,215,445 条/秒**，五轮区间约 2,135,193 至 2,231,030 条/秒；验收以五轮中位数不低于 1,200,000 为准。该结果来自 16 核 AMD Ryzen 7 9700X、Ubuntu 24.04 WSL2 和共享主机负载，不同机器、身份重复率或并发负载会有波动；接近全唯一身份的压力分布仍由 Rust 哈希状态机处理，峰值状态随唯一身份和真实分组数量增长。

另一份 [reports/worst-case-near-unique-benchmark.json](reports/worst-case-near-unique-benchmark.json) 记录了 Rust 内置流式基准在 1,200,000 条记录、约 1,188,000 个唯一身份下的五轮结果，中位数约 **1,217,861 条/秒**。该测量覆盖 JSONL 解析、版本核验和状态更新，不包含最终完整 JSON 报告写盘；官方 `acceptance.py` 的端到端门限使用上面的重复分片混合负载。

## 目录结构

```text
Cargo.toml                  零第三方依赖 Rust 包配置
src/contract.rs             字段别名、标量规范化、版本顺序、冻结记录模型
src/fastjson.rs             扁平 JSONL 字节级快速扫描，复杂 JSON 回退通用解析
src/json_min.rs             零依赖通用 JSON 解析器
src/json_out.rs             确定性 JSON 序列化和美化输出
src/engine.rs               个人身份状态机、分组 intern、报告聚合
src/stats.rs                2×2 计数、AF/PAF 和 Katz 区间
src/cli.rs                  estimate / bench 命令行入口
src/lib.rs                  库模块导出
tests/reference.py          Decimal 高精度整批独立参考
tests/frozen_cases.py       固定边界和综合交叉分片场景
tests/test_contract.py      CLI 冻结、随机分片和基准冒烟测试
acceptance.py               端到端验收、差异对拍、不变量和性能门限
benchmark.py                可复现的混合重复负载基准
examples/                   两个交叉分片样例和生成的示例报告
run_all_tests.sh            格式化、Clippy、测试和验收一键入口
```

## 设计取舍

Rust 核心不依赖第三方 crate，便于在离线评测环境构建，并保证热路径吞吐。Python 参考不共享 Rust 的聚合实现，只定义同一统计契约；随机测试同时打乱记录和分片顺序，避免按到达顺序“碰巧正确”。快速 JSON 扫描只针对本契约的扁平标量记录；遇到嵌套对象或数组会回退到完整 JSON 解析器，不会跳过无法理解的输入。
