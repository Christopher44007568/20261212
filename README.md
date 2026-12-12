# 分组区间覆盖率审计

这个工程从空仓库交付一个无第三方依赖的流式分组区间覆盖率审计器。它按“预测版本 × 分段”维护状态，能够发现全局覆盖率合格但长尾分段持续欠覆盖的问题，并输出每个分段的覆盖率、有效结局数、平均宽度、欠覆盖方向、首例异常和预测版本。

实现语言为 Go，只使用标准库。当前验证环境为 Go 1.27.5、Linux x86_64、16 核 CPU。

## 快速开始

运行全部单元测试和 CLI 测试。

```bash
make test
```

构建二进制。

```bash
make build
```

审计示例文件并输出 JSON 报告。

```bash
./bin/interval-coverage-audit examples/grouped-coverage.jsonl
```

查看可读文本报告。

```bash
./bin/interval-coverage-audit examples/grouped-coverage.jsonl --format text
```

将报告写入文件。

```bash
./bin/interval-coverage-audit shard-0.jsonl shard-1.jsonl --output coverage-report.json
```

从标准输入读取。

```bash
cat shard-*.jsonl | ./bin/interval-coverage-audit
```

## 输入契约

输入为 JSON Lines，每行一个 JSON 对象。多个文件按命令行顺序拼接，标准输入可与文件参数一起使用 `-` 表示。

规范预测记录包含以下字段。

```json
{
  "sequence": 1001,
  "sample_id": "sample-1001",
  "segment_id": "tail-7",
  "model_version": "v2",
  "lower": -1.25,
  "upper": 1.25,
  "outcome": 0.35
}
```

`outcome` 可以与区间在同一条预测记录中，也可以由单独的迟到标签事件提供。

```json
{"event_type":"label","sample_id":"sample-1001","model_version":"v2","outcome":0.35}
```

版本切换事件用于补充缺少显式版本的后续记录。

```json
{"event_type":"version","from_version":"v1","to_version":"v2"}
```

解析器接受常见字段别名，包括 `sampleId`、`record_id`、`prediction_id`、`segmentName`、`group_id`、`modelVersion`、`version`、`lower_bound`、`upper_limit`、`actual_value`、`ground_truth`、`label` 和 `timestamp`。身份优先级为 `sample_id`、`record_id`、`prediction_id`、`event_id`、`case_id`、`subject_id`、`user_id`。

## 审计口径

- 区间为闭区间，`lower <= outcome <= upper` 时计为命中，边界值不会被漏掉。
- 分组键固定为预测记录上的 `model_version` 和 `segment_id`。迟到标签按样本身份回到原预测的冻结版本。标签显式携带版本时会做版本核验，版本不一致则拒绝配对并计数；标签不带版本时按样本身份配对。不会把标签写到当前新版本或其他分段。
- `effective_outcome_count` 是去重后且具有数值结局的预测数。字段缺失、JSON `null` 和空字符串按缺失结局处理，不进入覆盖率分母。
- `coverage = hit_count / effective_outcome_count`。全局覆盖率由所有有效结局汇总，不是各分段覆盖率的简单平均。
- `average_width` 是有效结局对应区间宽度的平均值。宽度求和使用 Kahan 补偿。
- 目标覆盖率默认为 `0.9`，可通过 `--target` 修改。分段方向包括 `over`、`under`、`at_target` 和 `empty`。
- 任何已计算分段低于目标时，顶层 `audit_verdict` 为 `fail`，`audit_passed` 为 `false`。全局覆盖率正常不能抵消分段欠覆盖。
- `first_anomaly` 是该分段最早的未命中样本。存在 `sequence` 时按规范序列号选择，序列号相同时按摄入序号，因此乱序分片和不同文件到达顺序不会改变首例异常身份。没有序列号时使用全局摄入顺序。
- 同一版本、分段和样本身份的重复预测只保留第一条规范记录，后续记录计入 `duplicate_sample_count`。冲突内容不会覆盖首条记录。
- 重复标签计入 `duplicate_label_count`。标签先于预测到达时会保存在待配对状态，预测到达后完成配对。
- 标签版本与预测版本不一致时计入 `version_mismatch_label_count`，不回填该预测，并在诊断中保留未匹配计数。
- `--known-segment tail-7` 可重复传入，用于强制输出没有记录的空段。也可以使用 `v2::tail-7` 或 `v2/tail-7` 指定版本。空段输出 `status: "empty_segment"`，覆盖率和平均宽度为 `null`。
- 已有预测但所有结局都缺失或尚未配对时，分段输出 `status: "waiting_for_outcomes"` 和 `direction: "no_valid_outcomes"`。这与没有任何预测记录的 `empty_segment` 分开。
- 宽度为零的区间计入 `zero_width_count`，仍参与覆盖判定。默认把 `0 < width <= 1e-12` 的区间计入 `very_narrow_interval_count`，阈值可用 `--narrow-width` 修改。极窄和零宽样本不会被丢弃。
- 默认遇到非法 JSON 会记录到 `diagnostics.input_errors` 并继续处理。传入 `--strict` 后遇到第一条非法记录立即以非零状态退出。

当一个分段同时存在低于下界和高于上界的未命中样本时，`miss_direction` 输出 `mixed`。

## 输出结构

JSON 报告的主要顶层字段如下。

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 报告契约版本 |
| `target_coverage` | 本次审计目标覆盖率 |
| `audit_verdict` | `pass`、`fail` 或 `insufficient_evidence` |
| `global` | 全局有效结局、命中、覆盖率、宽度和方向 |
| `segments` | 每个预测版本和分段的完整审计结果 |
| `versions` | 按预测版本汇总的分段数、计数、覆盖率和方向分布 |
| `undercovered_groups` | 所有低于目标的分段及首个异常摘要 |
| `first_anomaly` | 全报告规范顺序最早的未命中样本 |
| `diagnostics` | 接收、事件分类、去重、迟到配对、版本核验、错误和状态规模计数 |

每个分段包含题目要求的 `coverage`、`effective_outcome_count`、`average_width`、`direction`、`undercoverage_direction`、`first_anomaly` 和 `model_version`，同时提供 `miss_direction`、上下越界计数、宽度统计、重复计数和空段状态。

文本模式输出相同口径的表格和首例异常详情，适合终端检查。

## Go API

```go
package main

import (
	"fmt"

	"github.com/Christopher44007568/20261212"
)

func main() {
	auditor := intervalcoverage.NewAuditor(intervalcoverage.DefaultConfig())
	line := []byte(`{"sequence":1,"sample_id":"s1","segment_id":"tail","model_version":"v2","lower":0,"upper":1,"outcome":5}`)
	if err := auditor.AddJSONLine(line, 0, "shard-0.jsonl"); err != nil {
		panic(err)
	}
	report := auditor.Report()
	fmt.Println(report.Global.Coverage, report.AuditVerdict)
}
```

`Auditor` 是流式状态机。调用方可以逐行或逐分片喂入记录，`Report` 可在任意时刻生成当前快照。分组 map 随活跃的版本和分段增长，去重集合按分段保存样本身份，未配对预测和标签只保留必要的等待状态。

## 性能验证

`benchmark.py` 会构建 CLI，生成 1,500,000 条约 131 字节的 JSONL 记录，执行 5 轮端到端测量并写入 `benchmark-report.json`。测量范围包含文件读取、自定义 JSON 扫描、字段解析、去重、聚合、首例选择和 JSON 报告写出。

在当前共享开发机上的最近一次脚本结果为中位数 `1,511,486.237 records/s`，脚本按中位数门禁 `1,500,000 records/s` 判定通过。相同最终二进制直接连续处理 `/tmp` 下的 150 万行夹具时，典型耗时约 `0.96s`，对应约 `1.56M records/s`。同机并行任务会带来单轮调度波动，详细轮次和主机信息见 [benchmark-report.json](benchmark-report.json)。

运行方式。

```bash
python3 benchmark.py --records 1500000 --rounds 5
```

Go 层还提供 `BenchmarkAddRecordCanonical` 和依赖 `/tmp/cover-1.5m.jsonl` 的文件基准，可使用以下命令运行。

```bash
go test -run '^$' -bench 'BenchmarkAddRecordCanonical' -benchtime=3000000x .
```

## 测试与验证范围

`coverage_test.go` 和 `cmd/interval-coverage-audit/main_test.go` 覆盖以下场景。

- 烟雾数据、闭区间边界、零宽区间和首例异常字段。
- 全局覆盖率合格但长尾分段低于目标时，顶层审计必须失败。
- 物理分片乱序后按 `sequence` 选择首例异常。
- 标签先到、标签后到、预测携带内联结局和版本不匹配。
- 字段缺失、`null` 结局、空字符串结局和强制空段。
- 极窄区间、阈值边界和零宽区间保留。
- 精确重复和冲突重复只计一次。
- 非法 JSON 的收集模式和 `--strict` 模式。
- 分段自然排序、JSON 序列化、CLI 文件、stdin、文本输出、报告文件和未知参数。

最近执行结果。

```bash
go vet ./...
go test ./... -count=1
go test -race ./... -count=1
```

三项均通过。

## 目录结构

```text
cmd/interval-coverage-audit/
  main.go          CLI 参数解析、文件和 stdin 读取、输出
  main_test.go     CLI 测试
coverage.go        流式状态机、分组、配对、去重和方向判定
jsonline.go        无反射 JSONL 扫描和常见字段别名
decimal.go         JSON 数值解析
report.go          JSON 报告模型和汇总
text.go            终端文本报告
natural.go         tail-1、tail-2、tail-10 自然排序
coverage_test.go   业务口径和边界测试
coverage_bench_test.go Go 基准
benchmark.py       150 万条端到端性能脚本
examples/          可运行示例
Makefile           常用构建、测试和基准入口
```
