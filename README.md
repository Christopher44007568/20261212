# 方向审计（Direction Audit）

零第三方依赖的圆形方向审计库和命令行工具。它把角度归一化到 `[0, 360)`，
用精确的“方向值 -> 出现次数”桶作为流式状态，再通过环形向量统计和一次
环形间隙扫描计算集中量、主方向、跨零边界状态、有效角度数与均匀性。

## 解决的问题

普通线性直方图把 `350°` 和 `10°` 放在坐标轴两端，可能把同一个跨零簇拆成
两个峰值。本实现始终把 `0°/360°` 视为同一个环形边界：

- 桶状态按归一化后的真实方向键合并，重复方向和等价角度（如 `45` 与 `405`）
  落到同一桶。
- 环形向量均值使用 `Σw·(cos θ, sin θ)`，跨零簇会得到接近 `0°` 的单一中心。
- 边界扫描显式计算最高桶到最低桶加 `360°` 的 wrap gap，并与普通相邻间隙
  一起比较，尾扇区 `359°` 附近不会被线性排序漏掉。
- 分片只合并精确桶计数，因此连续切分、交错切分和增量添加与整批输入一致。

## 快速使用

```python
from direction_audit import audit_directions

report = audit_directions([350, 355, 0, 5, 10])

print(report["valid_angle_count"])       # 5
print(report["concentration"])           # 约 0.9924
print(report["primary_direction_degrees"])  # 0.0
print(report["cross_zero_boundary"]["crosses_zero"])  # True
print(report["uniformity"]["label"])    # concentrated
```

弧度输入使用 `unit="radian"`：

```python
report = audit_directions([0.0, math.pi / 2, math.pi, 3 * math.pi / 2], unit="radian")
```

### 增量和分片

```python
from direction_audit import DirectionAuditor

auditor = DirectionAuditor()
auditor.add_many(shard_a)

other = DirectionAuditor()
other.add_many(shard_b)
auditor.merge(other)
report = auditor.audit()
```

更直接的分片合并方式是为每个分片创建 `DirectionAuditor`，然后调用
`merged.merge(shard)`。合并只累加桶计数和计数状态，不依赖分片顺序。

## 命令行

```bash
# JSON 数组
echo '[350, 355, 0, 5, 10]' | python3 -m direction_audit

# JSON 文件，也支持 --input
python3 -m direction_audit angles.json --pretty
python3 -m direction_audit --input angles.json --output report.json

# JSONL，每行可以是数字或 {"angle": 350} 等记录
python3 -m direction_audit angles.jsonl

# CSV，识别 angle/direction/bearing/heading/degrees/value 表头
python3 -m direction_audit angles.csv

# 弧度输入
python3 -m direction_audit angles.json --unit radian
```

缺少输入文件或输入不是受支持格式时，CLI 向 stderr 输出 `input_error` JSON
并以非零状态退出。`NaN`、无穷、不可解析字符串和 `None` 不会被当作 `0°`，
它们计入 `invalid_angle_count`，有效统计只使用有限角度。

## 输出契约

报告是 JSON 可序列化字典，主要字段如下。

| 字段 | 含义 |
| --- | --- |
| `status` | `ok`、`ok_with_invalid_angles`、`empty` 或 `invalid_input`。 |
| `valid_angle_count` | 参与环形统计的有限角度数。 |
| `invalid_angle_count` | 被拒绝的非有限或不可解析观察数。 |
| `bucket_count` | 归一化后真实方向桶数，状态规模随该值增长。 |
| `concentration` / `resultant_length` | 加权合向量长度除以有效角度数，范围 `[0, 1]`。 |
| `circular_variance` | `1 - concentration`。 |
| `mean_direction_degrees` | 环形向量主方向，归一化到 `[0, 360)`。合向量完全抵消时为 `null`。 |
| `primary_direction_degrees` | 边界感知后的主方向。跨零相邻桶会合并为一个环形中心。 |
| `primary_directions` | 可确定单一主方向时为 `[主方向]`。完全平局且合向量抵消时返回各平局方向。 |
| `primary_tie_state` | `none`、`near`、`exact`、`merged_exact_buckets` 或 `empty`。 |
| `mode_tie_state` | 原始最高计数桶的平局状态，用于区分精确平局和接近平局。 |
| `uniformity.label` | `uniform`、`concentrated` 或 `unknown`。 |
| `uniformity.is_uniform` | 布尔值，空输入为 `null`。 |
| `rayleigh` | Rayleigh 统计量 `Z = |Σw e^{iθ}|² / N` 和大样本近似 `p ≈ exp(-Z)`。 |
| `cross_zero_boundary` | 跨零状态、wrap gap、最大间隙、扇区起止边、尾距和零权重。 |

均匀性判断使用固定且可复现的规则。单桶或 `concentration >= 0.8` 直接判为
集中。否则使用 Rayleigh 近似检验，`p < 0.01` 判为集中，其余判为均匀。空输入
为 `unknown`。整体旋转只改变坐标方向，不改变 `concentration` 和均匀性标签。

精确平局和接近平局分开报告。原始最高桶计数完全相同时为 `exact`。唯一最高桶
与第二高桶的计数差不超过最高计数的 5% 且至少差 1 时为 `near`。跨零两侧的
精确相邻桶可以在主方向层合并为一个环形中心，但 `mode_tie_state` 仍保留原始
桶平局信息。

## 验证

```bash
python3 -m unittest discover -s tests -v
```

17 个 unittest 覆盖空角度、单点、全同角、重复等价方向、跨零扇区、`359°`
尾扇区、精确/接近平局、无效值、弧度、JSON/JSONL/CSV CLI、缺文件、连续与
交错分片、增量合并，以及 80 位 Decimal 独立参考的数值一致性。

性能基准：

```bash
python3 tests/benchmark.py --repeats 5 --output artifacts/benchmark-report.json
```

基准的计时包含归一化、精确桶更新、环形向量计算、边界扫描和报告构造。旋转
负载额外包含旋转输入构造。CLI 基准包含进程启动、JSON 解析、审计和写文件。
门槛为所有库负载中位数和 CLI 端到端吞吐均不低于 `800,000` 角度/秒。

本次交付生成的 `artifacts/benchmark-report.json` 在当前 Ubuntu 24.04、
Python 3.12、16 核环境、5 轮重复测试中的中位数为：

- 1,000,000 个互不相同方向桶：约 `1,561,612` 角度/秒。
- 250,000 个重复桶：约 `3,450,231` 角度/秒。
- 26 个跨零加权扇区桶：约 `5,415,285` 角度/秒。
- 含 `352.5°` 旋转构造的跨零负载：约 `4,668,148` 角度/秒。
- CLI JSON 端到端：约 `1,703,255` 角度/秒。

百万桶状态实测字典表约 `41,943,128` 字节，浮点键对象约 `24,000,000` 字节，
状态规模与真实方向桶数一致。

## 项目结构

```text
direction_audit/
  __init__.py   # 公共 API
  core.py       # 归一化、增量桶、环形统计和报告
  cli.py        # JSON/JSONL/CSV 命令行
  __main__.py   # python -m direction_audit
tests/
  reference.py                  # 80 位 Decimal 环形参考
  test_direction_audit.py       # 17 个契约测试
  benchmark.py                  # 性能与状态增长基准
artifacts/
  benchmark-report.json         # 本次通过的基准报告
```
