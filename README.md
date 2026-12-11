# 二元事件序列运行段随机性审计

这个工程提供无第三方依赖的二元事件序列运行段（run）审计。核心目标是让固定大小的批次切分、重复批次和多次调用都得到同一条逻辑序列的精确段身份，不在批次边界重置当前连续段长度。

## 交付能力

- 输出有效位数、段数、零位和一位计数。
- 输出首段和尾段的段序号、比特值、全局起止位置、长度，以及对应的一基位置。
- 输出最早出现的最长段身份和同长度段数量。多个最长段并列时确定性选择最早段。
- 输出分块状态，包括调用批次数、空批次数、边界核验次数、同比特边界数、异比特边界数、尾段刷新次数和状态重置次数。
- 输出异常位置。默认规则用族系无关的并集上界标记过长常数段，也可以用 `--max-run-length` 或 `long_run_limit` 指定固定阈值。
- 输出 Wald-Wolfowitz 运行检验结果。长度不超过 200 时使用精确运行分布，更长序列使用正态近似。
- 提供精确整序列参考实现 `run_audit.reference_audit`，测试用它对所有分块方式做差分。

位置约定为全局零基偏移。`start` 和 `end` 是包含端点的零基位置，`start_position` 和 `end_position` 是对应的一基位置。段序号 `index` 从 1 开始。

## 环境与运行

工程只使用 Python 标准库，要求 Python 3.10 及以上。当前验证环境为 Python 3.12.3。

运行全部单元测试。

```bash
python3 -m unittest discover -s tests -v
```

运行性能基准。默认处理 10,000,000 位，每批 4096 位，重复 5 次，并把报告写入 `benchmark-report.json`。

```bash
python3 benchmark.py
```

也可以指定位数、批大小和重复次数。

```bash
python3 benchmark.py 2000000 4096 5
```

## 命令行示例

审计一个位串，并按 3 位分块。

```bash
python3 -m run_audit.cli 01000000010 --chunk-size 3
```

标记长度达到 64 的跨批长段。

```bash
python3 -m run_audit.cli "01$(python3 -c 'print("0" * 64)')10" --chunk-size 7 --max-run-length 64
```

上面的 shell 示例包含命令替换，实际功能也可以直接传入完整字面值。

从标准输入读取文本位串。

```bash
printf '0100011101\n' | python3 -m run_audit.cli
```

从 JSON 读取批次数组，每个批次可以是 `"010"` 这样的位串或 `[0, 1, 0]` 这样的整数数组。

```bash
echo '[["01", "000"], ["11"]]' | python3 -m run_audit.cli --chunks-json
```

读取文本文件时会去除空白字符。读取原始字节事件时使用 `--raw-events`，此时每个字节是一个事件，支持数值 `0/1` 或 ASCII `48/49` 两种编码。

## Python API

```python
from run_audit import audit_sequence, audit_split, audit_chunked, reference_audit

sequence = "01" + "0" * 64 + "10"

whole = audit_sequence(sequence, long_run_limit=64)
chunked = audit_split(sequence, chunk_size=7, long_run_limit=64)
batches = [sequence[i:i + 7] for i in range(0, len(sequence), 7)]
streamed = audit_chunked(batches, long_run_limit=64)
reference = reference_audit(sequence, long_run_limit=64)

assert chunked.longest_run == whole.longest_run == reference.longest_run
assert chunked.first_run == reference.first_run
assert chunked.last_run == reference.last_run
assert chunked.anomaly_positions == reference.anomaly_positions

print(whole.to_json())
```

需要显式管理流式生命周期时使用 `RunAuditor`。

```python
from run_audit import RunAuditor

auditor = RunAuditor(long_run_limit=8)
auditor.feed("010000")
auditor.feed("00011")
report = auditor.finish()

# finish 后不能继续 feed。处理另一条序列时调用 reset()。
auditor.reset()
auditor.feed("111000")
new_report = auditor.finish()
```

## 分块不变量

`RunAuditor.feed` 按逻辑顺序消费批次。当前未闭合尾段的比特、起点和长度保存在固定标量状态中。新批次的第一个有效事件会触发一次边界核验。若边界两侧比特相同，尾段长度继续累加。若不同，旧段在全局位置闭合，新段从当前全局位置开始。

因此 chunk size 只影响 `chunk_status` 中的调用和边界计数，不影响 `valid_bit_count`、`run_count`、首段、尾段、最长段、并列数、异常位置和运行检验。空批次只增加空批次计数，不改变逻辑序列。重复批次按出现次数完整拼接，不会去重。

扫描器自身不保存所有批次或所有段。它只维护当前段、聚合计数、首段、最早最长段和并列计数。`anomaly_positions` 是要求返回的异常结果集合，其大小取决于命中规则的异常段数量。

## 验证范围

`tests/test_run_audit.py` 包含 14 个 unittest 用例，覆盖以下场景。

- 空字符串、空 bytes、空数组和空迭代器。
- 全零、全一、单点和 32 位常数序列。
- 交替序列的最长段并列与最早选择。
- 64 位长段跨多个 7 位批次边界，精确断言最长段为 `RunIdentity(3, 0, 2, 65, 64)`。
- 长度 0 到 10 的全部 2047 个二元串，每个序列使用多种 chunk size 与精确参考比较。
- 确定性随机序列、构造长段、重复模式和随机切批。
- 字符串、ASCII bytes、数值 bytes、list、tuple、memoryview 和生成器输入表示。
- 重复批次、空批次穿插、连续函数调用和 `RunAuditor.reset()` 复用。
- 非法比特的全局位置报错。
- CLI 普通参数和 JSON 批次输入。

最近一次完整测试结果为 14 个用例全部通过。最近一次 `python3 benchmark.py` 在本机得到中位数约 `10.34 Mbit/s`，五轮最低速率约 `9.94 Mbit/s`，门禁为 `5 Mbit/s`。详细计时和边界成本见 `benchmark-report.json`。性能计时包含字符串归一化、固定分块、全部边界核验和尾段刷新。

## 目录结构

```text
run_audit/
  __init__.py       公共 API 导出
  core.py           数据模型、分块安全扫描器、统计与异常规则
  reference.py      独立的精确整序列参考实现
  cli.py            命令行入口
  __main__.py       支持 python -m run_audit
tests/
  test_run_audit.py 差分、边界、生命周期和 CLI 测试
benchmark.py        吞吐基准与参考一致性检查
benchmark-report.json 最近一次基准报告
pyproject.toml      包元数据和控制台入口
```
