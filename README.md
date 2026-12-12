# Cubic Spline

无外部运行时依赖的 C++17 三次样条内核，提供 C ABI、Python `ctypes`
接口、JSON CLI、任意精度差分测试和严格性能验收。默认自然边界，也支持
夹持边界。控制点、规范节点、逻辑区间、系数和恢复身份均不可变。

## 核心契约

- 每次查询同时返回插值值、一阶导数、左右控制节点、逻辑区间索引、
  唯一分片索引、区间状态和查询状态。
- 控制点允许相邻重复，但重复 `x` 必须具有相同 `y`；不同 `y` 会立即报
  `CONFLICTING_DUPLICATE`，绝不静默覆盖。
- 重复点仍保留在控制点数组中。由重复点形成的逻辑空区间保留为
  `EMPTY`，其 `segment_index` 为 `UINT32_MAX`。查询永远不会借用邻段来
  填补空区间。
- 内部节点上的查询归入右侧活动区间；右端点归入最后一个活动区间。
  左右端点和内部节点的状态分别报告为 `left_boundary`、`right_boundary`
  和 `at_knot`。
- 空区间、断点继续、极值曲率和高密度查询可以同时存在。样条在规范节点
  处保持连续，并保留正确的左右节点归属。
- 恢复格式保存完整控制顺序、规范节点、双 double 展开的 `long double`
  系数、边界条件和内容指纹。校验失败、重排、截断或身份漂移直接报错，
  不使用“重算后继续”的静默回退。
- 查询路径不写缓存、不按查询数分配状态。持久内存只由控制点、节点、
  分片和逻辑区间数量决定，即 `O(n)`。

## 边界与状态

```text
BoundaryMode:  natural | clamped
QueryState:    inside | left_boundary | at_knot | right_boundary | outside
IntervalState: active | empty | none
```

夹持边界要求同时给出左右一阶导数。自然边界令两端二阶导数为零。域外
查询返回 `value = derivative = NaN`、状态 `outside`，且不虚构节点归属。

逻辑区间按原始控制点配对：区间 `i` 连接控制点 `i` 与 `i + 1`。
`x[i] == x[i+1]` 时该区间为 `empty`；活动区间才映射到规范三次分片。

## 精度与性能

`accuracy_probe.py` 使用 Python `Decimal` 100 位精度独立求解三角方程，
覆盖自然边界、夹持边界、重复节点、空区间、尖锐极值、高密度查询，以及
序列化恢复后的边界导数符号。边界端点和导数复核计入准确性成本。

本机一次完整验收结果：

| 指标 | 结果 | 门限 |
|---|---:|---:|
| 最大插值绝对误差 | `4.55e-13` | `< 1e-9` |
| 最大一阶导数绝对误差 | `4.66e-10` | `< 1e-9` |
| 最大归一化导数误差 | `1.47e-15` | `< 1e-9` |
| 恢复后身份保持 | `true` | 必须 |
| 恢复后边界导数符号保持 | `true` | 必须 |
| 中位查询速率 | `17.25M/s` | `>= 10M/s` |
| 最低查询速率 | `15.70M/s` | `>= 10M/s` |
| 每控制点驻留字节比 | `1.0003x` | `< 1.05x` |
| 峰值 RSS 比（1k→8k 控制点） | `1.14x` | `< 2.0x` |

性能测试每秒写出完整的 40 字节查询结果，并同时覆盖边界复核、密集区间
查询、重复节点和高曲率数据。查询使用固定大小批次轮转，实际峰值 RSS
约 `9.0–10.3 MiB`，不会随查询总数增长。速率取决于机器；门限是严格
失败条件，不以低延迟掩盖上面的结构性错误。

## 构建与验收

```bash
make all                 # 共享库、原生测试、原生基准
make test                # C++ 契约测试 + Python 差分/恢复/内存测试
make bench               # 一次原生吞吐测试
./run_acceptance.sh      # 构建、测试、精度、性能、CLI 全量验收
```

完整验收写出：

- `artifacts/accuracy-report.json`
- `artifacts/benchmark-report.json`
- `artifacts/acceptance-report.json`
- `artifacts/test-report.txt`

## 快速使用

C++：

```cpp
#include "cubic_spline.hpp"

auto spline = cspline::Spline::build({
    {0.0, 0.0}, {1.0, 1.0}, {2.0, 0.0},
});
cspline::QueryResult result = spline.evaluate(0.5);
// result.value, result.derivative, result.left_node,
// result.right_node, result.interval_index, result.state
```

Python：

```python
from cubic_spline import Spline

spline = Spline([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
result = spline.evaluate(0.5)
print(result.as_dict())

restored = Spline.from_bytes(spline.to_bytes())
assert restored.identity == spline.identity
```

CLI：

```bash
python3 -m cubic_spline eval examples/points.json --query 0.375
python3 -m cubic_spline info examples/points.json
python3 -m cubic_spline bench --n 4096 --queries 12000000
```

输入 JSON 接受 `points`、可选 `boundary` 和 `queries`。`boundary` 可以是
`"natural"` / `"clamped"`，也可以是
`{"mode":"clamped","left_derivative":3.0,"right_derivative":-2.0}`。

更完整的 C/C++/Python 字段与错误码见 `README_API.md`。

## 限制

- 控制点必须按 `x` 非递减给出；倒序不会被静默排序。
- 同一 `x` 的非相邻出现因排序约束不可能存在；同一 `x` 的不同 `y`
  表示不连续函数，直接拒绝。
- 输出为 `double`。极端大幅值结果的绝对舍入误差受 `double` 的 ulp
  限制；高幅值对照同时使用按幅值归一化误差。
