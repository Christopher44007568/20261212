# API

## C++

```cpp
#include "cubic_spline.hpp"

using cspline::BoundaryMode;
using cspline::BuildOptions;
using cspline::Point;
using cspline::Spline;

BuildOptions options;
options.mode = BoundaryMode::Clamped;
options.left_derivative = 3.0;
options.right_derivative = -2.0;

Spline spline = Spline::build(
    {{0.0, 0.0}, {1.0, 2.0}, {2.0, 0.0}}, options);

cspline::QueryResult result = spline.evaluate(0.5);
```

关键成员：

- `evaluate(x)`、`evaluate_many(x, count, out)`：查询值、导数和归属。
- `serialize()`、`deserialize(data, size)`：带身份校验的恢复。
- `identity()`：128 位内容身份。
- `control_count()`、`knot_count()`、`segment_count()`、
  `interval_count()`、`empty_interval_count()`、
  `duplicate_group_count()`。
- `interval(index)`、`empty_intervals()`：逻辑区间表和空区间列表。
- `storage_bytes()`：内核持久内存估算。
- `domain_start()`、`domain_end()`、`boundary_mode()`。

构造失败抛出 `cspline::Error`，其 `status()` 返回下表中的状态码。
拷贝 `Spline` 只共享不可变状态；恢复会创建新的不可变实例。

## 查询结果

```cpp
struct QueryResult {
    double value;
    double derivative;
    uint32_t left_node;
    uint32_t right_node;
    uint32_t interval_index;
    uint32_t segment_index;
    IntervalState interval_state;
    QueryState state;
};
```

- `left_node` / `right_node` 是原始控制点数组索引。
- `interval_index` 是原始控制点配对形成的逻辑区间索引。
- `segment_index` 是规范三次分片索引；空区间为 `UINT32_MAX`。
- 域外返回 NaN、`UINT32_MAX` 索引、`IntervalState::None` 和
  `QueryState::Outside`。

## C ABI

```c
#include "cubic_spline.h"

int status = 0;
cspline_context* context = cspline_create(
    x, y, count, CSPLINE_NATURAL, 0.0, 0.0, &status);

cspline_query_result result;
cspline_evaluate(context, 0.5, &result);

size_t size = cspline_serialized_size(context);
uint8_t* bytes = malloc(size);
size_t written = 0;
cspline_serialize(context, bytes, size, &written);

int restore_status = 0;
cspline_context* restored =
    cspline_deserialize(bytes, written, &restore_status);

cspline_destroy(restored);
cspline_destroy(context);
free(bytes);
```

批量查询：

```c
cspline_evaluate_many(context, queries, query_count, results);
```

`cspline_evaluate_many` 写出与输入等长的 40 字节结果数组。输入和输出
不得为空（`count > 0` 时），否则返回 `CSPLINE_INVALID_ARGUMENT`。

## Python

```python
from cubic_spline import Spline

spline = Spline(
    [(0.0, 0.0), (1.0, 2.0), (2.0, 0.0)],
    boundary="clamped",
    left_derivative=3.0,
    right_derivative=-2.0,
)

result = spline.evaluate(0.5)
print(result.value)
print(result.derivative)
print(result.left_node, result.right_node)
print(result.interval_index, result.segment_index)
print(result.interval_state.name, result.state.name)

for interval in spline.intervals():
    print(interval.as_dict())

restored = Spline.from_bytes(spline.to_bytes())
assert restored.identity == spline.identity
```

主要方法和属性：

- `evaluate(x) -> QueryResult`
- `evaluate_many(values) -> list[QueryResult]`
- `interval(index) -> IntervalInfo`、`intervals()`、`empty_intervals()`
- `to_bytes()` / `serialize()`、`from_bytes()` / `deserialize()`
- `identity`、`domain`、`boundary_mode`
- `control_count`、`knot_count`、`segment_count`、`interval_count`
- `empty_interval_count`、`duplicate_group_count`、`storage_bytes`
- `close()`，也支持上下文管理器

Python 在首次导入时若 `build/libcubicspline.so` 不存在，会执行
`make lib`。设置 `CUBIC_SPLINE_LIB` 可指定其他共享库路径。

## 区间状态

```python
from cubic_spline import IntervalState, QueryState

IntervalState.ACTIVE   # 0，映射到一个规范分片
IntervalState.EMPTY    # 1，重复控制点形成的零宽逻辑区间
IntervalState.NONE     # 255，域外查询

QueryState.INSIDE
QueryState.LEFT_BOUNDARY
QueryState.AT_KNOT
QueryState.RIGHT_BOUNDARY
QueryState.OUTSIDE
```

内部规范节点上的查询归入右侧区间，因此 `at_knot` 结果的
`left_node/right_node` 不会指向空区间。右端点的 `right_boundary`
归入最后一个活动区间。

## 状态码

| 数值 | C / C++ | 含义 |
|---:|---|---|
| 0 | `OK` | 成功 |
| 1 | `EMPTY_INPUT` | 控制点为空 |
| 2 | `TOO_FEW_POINTS` | 少于两个不同 `x` |
| 3 | `INVALID_ARGUMENT` | 参数或索引非法 |
| 4 | `NON_FINITE_INPUT` | 坐标或边界导数非有限 |
| 5 | `UNSORTED_CONTROL_POINTS` | `x` 非递增排列 |
| 6 | `CONFLICTING_DUPLICATE` | 同一 `x` 的 `y` 不一致 |
| 7 | `NUMERIC_FAILURE` | 三角求解或系数超范围 |
| 8 | `OUT_OF_MEMORY` | 分配失败 |
| 9 | `BAD_SERIALIZATION` | 格式、长度或校验和损坏 |
| 10 | `IDENTITY_MISMATCH` | 顺序、身份或恢复内容漂移 |
| 11 | `INVALID_STATE` | 无效上下文或对象 |
| 12 | `BUFFER_TOO_SMALL` | 序列化目标缓冲不足 |

重复 `x` 不会触发状态 6 的条件是相邻点的 `y` 完全相同。此时重复点仍
保留在控制点表，空区间状态和索引均可观察。

## 恢复格式

二进制格式固定 128 字节头，包含：

- 魔数、版本、头长度和字节序标记；
- 规范方向与系数存在标志；
- 边界模式、边界导数、控制点/节点/分片数量；
- 128 位内容身份和 payload 校验和。

payload 保存原始控制点顺序、规范节点首末控制点索引，以及每个分片的
`b/c/d` 双 double 展开和逻辑区间索引。恢复时逐项验证规范顺序、重复点
一致性、系数展开、计数、校验和及身份指纹。任何不一致都失败，不会重排
控制点或静默重建样条。

## JSON CLI

```bash
python3 -m cubic_spline eval input.json --query 0.5 --output result.json
python3 -m cubic_spline info input.json
python3 -m cubic_spline bench --n 4096 --queries 12000000
```

`eval` 输出每个查询的完整字段；`info` 额外输出逻辑区间表。输入为 `-`
时从标准输入读取 JSON。
