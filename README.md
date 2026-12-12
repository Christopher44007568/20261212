# 首位数字符合性审计

面向被人工拆分为多个分段的金额记录，提供零第三方依赖的 C++17 流式审计器和独立 Python 高精度参考。系统同时输出总体与每个分段的 1–9 首位计数、有效样本数、Benford 偏离量、可疑分段身份、规则命中和首个异常位置。

## 快速开始

```bash
make test          # 编译并运行 74 项 C++ 核心检查
make acceptance    # 构建 CLI，运行 32 项端到端/Decimal 差分验收
make bench         # 生成 500 万记录基准，运行 5 轮并写性能报告

./build/leading-digit-audit examples/sample.jsonl
./build/leading-digit-audit --format csv examples/sample.csv
```

验收报告写入 `artifacts/acceptance-report.json`，性能报告写入 `artifacts/benchmark-report.json`。

## 输入契约

主输入是 JSON Lines，每行一条记录。可识别字段包括：

- 金额：`amount`、`value`、`total`
- 分段身份：`segment_id`、`segment`、`group_id`
- 记录身份：`record_id`、`id`
- 全局位置：`position`、`seq`

```json
{"record_id":"tx-0001","segment_id":"north-2026-01","position":0,"amount":"123.45"}
```

也支持带表头的 CSV/TSV。表头可使用 `record_id,segment_id,amount,position`，并识别常见别名和中文列名。没有 `position` 时，使用该输入流中的零基记录序号；`line` 始终保存一基物理行号。

金额按词法十进制文本解析，不转换为 `double`。因此以下缩放都得到相同首位：

```text
1, 10, 100, 1000, 1e0, 1e3, 0.1, 0.01, 0.001
```

支持正负号、小数点、科学计数法和任意长度尾数/指数。`0`、`0.000`、空值、`NaN`、`Infinity` 和语法错误记为无效记录。负数按绝对值的首个有效数字归类。重复记录是不同输入行，会分别计数，不做去重或合并。

## 统计口径

Benford 期望首位份额为

```text
p_d = log10(1 + 1/d), d = 1..9
E_d = N_valid * p_d
```

每个数字输出计数、期望计数、计数差、观测份额、期望份额、份额差、绝对份额差和边际标准化残差。每个分段还输出：

- `mad = mean(|C_d/N - p_d|)`
- `max_abs_share_deviation` 及对应数字
- Pearson 卡方统计量和自由度 8 的 p 值
- `sample_status`：`empty`、`tiny`（少于 30 个有效样本）或 `adequate`
- `triggered_rules`
- `first_anomaly`、`first_invalid` 和 `first_record`

默认审计策略把满足任一条件的分段标为 `suspicious`：

1. `mad > 0.015`，即常用 Benford MAD 非合规边界。
2. 任一首位数字的绝对份额偏离 `>= 0.10`。
3. 卡方检验 `p < 0.05`。

阈值是显式审计筛选策略，不是隐藏在计数中的判定。所有原始偏离量都会输出，可通过 `--mad-limit`、`--digit-share-limit`、`--chi-alpha` 和 `--no-chi-square` 调整。空分段不会除以零，也不会被伪造成合规或可疑。

## 首个异常位置

位置对象包含 `position`（零基逻辑位置）、`line`（一基行号）、`source`、`record_id`、`segment_id`、`digit`、`kind` 和 `reason`。

- `first_invalid` 是最早的无效金额或不可解析行。
- 可疑分段的 `first_anomaly` 选择触发逐数字效应规则的最早首位标记；若仅 MAD 或卡方规则命中，则使用该分段最大偏离数字的最早出现位置。
- 顶层 `first_anomaly` 是无效记录异常与分段分布异常中按逻辑位置最早的一个；`first_distribution_anomaly` 单独保留分布异常。

分片合并使用固定的 9 桶计数相加，并合并每个数字、首个无效记录和首条记录的最早位置标记。验收把同一 300 条核心场景切成 4 个分片，按逆序传入 CLI；计数、可疑分段顺序、身份和位置仍与整文件及 Decimal 参考一致。分片若使用各自本地行号，应在记录中提供全局 `position`，或按逻辑拼接顺序处理。

## 防掩盖约束

- 1–9 九个首位始终独立计数，不合并相邻数字。
- 所有合法极端量级都按词法首位计入，不删除大值、小值或超长科学计数法。
- 每个分段使用自己的 `valid_sample_count` 作为分母，不使用全局分母或批内临时分母。
- 流式处理不保存原始记录；每条记录只进入固定数字桶和分段固定元数据。内存状态随不同分段数增长，不随历史记录数增长。
- 总体指标和分段指标同时输出。核心验收构造了总体 MAD 约 0.001、但 `A-biased-digit-3` 与 `B-offset-digit-1` 均可疑的场景，并断言分段身份和首个位置。

## 性能

当前验证环境为 AMD Ryzen 7 9700X、16 个逻辑 CPU、Ubuntu 24.04、g++ 13.3，单进程测量。`python3 benchmark.py 5000000 5` 的端到端中位数为：

| 格式 | 中位数记录/秒 | 门禁 |
|---|---:|---:|
| CSV | 7,156,899 | 5,000,000 |
| JSONL | 9,004,785 | 5,000,000 |

计时包含进程启动、文件读取、格式解析、精确首位提取、分段聚合、策略计算和 JSON 序列化。500 万记录、16 个分段时 CLI 峰值 RSS 约 4 MB。多轮中个别轮次受宿主调度影响出现下降，但中位数和正确性门禁通过，完整数据见 `artifacts/benchmark-report.json`。

## 验证与参考实现

- `tests/test_audit.cpp` 覆盖词法边界、十幂缩放、零/非法值、重复计数、分段分母、空报告、卡方尾概率、合并顺序和首个位置，共 74 项检查。
- `leading_digit_audit/reference.py` 使用 80 位 Decimal 独立计算 Benford 份额和卡方尾概率，并提供同语义流式参考累加器。
- `acceptance.py` 生成空文件、仅表头 CSV、十幂缩放、重复记录、5000 字符级极端量级、无效记录、CSV、12,000 条随机差分和核心反向分段场景，共 32 项检查。
- 最终验收结果为 32/32 通过，详见 `artifacts/acceptance-report.json`。
- 已用 `-fsanitize=address,undefined` 编译并运行 C++ 测试和核心 CLI，未报告内存或未定义行为。

## 目录结构

```text
include/leading_digit_audit/audit.hpp  核心计数、策略、合并和 JSON 报告
src/cli.cpp                            JSONL/CSV/TSV 流式解析与命令行
tests/test_audit.cpp                    C++ 核心单元测试
leading_digit_audit/reference.py       Decimal 冻结参考
acceptance.py                          端到端差分验收
benchmark.py                           性能基准
examples/                              JSONL/CSV 示例
Makefile                               构建、测试、验收和基准入口
```
