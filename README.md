# 20261212

## 批量多边形面积（batch_polygon_area）

`batch_polygon_area.py` 对一批多边形输出有向面积、绝对面积、绕序、首尾点身份、
错误状态和顶点数。空顶点集在 `errors` 中记录本地顶点下标 `0`，有效多边形记录
`-1`。非有限坐标、非二维点或边交叉项溢出同样返回错误，错误位置的面积为
NaN、绕序为 0、首尾身份为 false。

### 输出（`AreaResult`）

| 字段 | 含义 |
| --- | --- |
| `signed_areas` | 有向面积，float64；错误位置为 NaN |
| `absolute_areas` | 有向面积的绝对值；错误位置为 NaN |
| `windings` | 精确绕序：`1` 逆时针、`-1` 顺时针、`0` 无面积方向 |
| `closed` | 首点和尾点两个坐标位模式完全相同时为 true |
| `errors` | 错误顶点的本地下标；有效多边形为 `-1` |
| `vertex_counts` | 每个多边形的原始顶点数，不删除重复首点或共线点 |

### 语义

* 重复首点只参与首尾身份判断，不产生额外的闭合边。
* 共线点、单点和双点多边形均保留原始顶点；面积按有效鞋带边计算。
* 面积数值由每条边相同的 float64 交叉项经 `math.fsum` 归约。
* 绕序使用 `Fraction` 精确符号。普通多边形直接使用浮点和符号；当抵消可能
  改变符号时，批量路径自动执行精确核验，因此浮点面积为零或带相反微小符号时
  仍能与高精度参考的绕序一致。
* 批量处理器不保存上一条多边形的面积、绕序或首尾状态；空批返回空数组，尾
  多边形不会复用上一状态。
* 输入坐标只读，反向绕序和闭合点处理都不会修改调用方数组。

### 接口

```python
from batch_polygon_area import BatchPolygonArea, polygon_area_batch

processor = BatchPolygonArea()
nested = [
    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
    [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)],
    [],
]
result = processor.area_batch(nested)

# 性能敏感调用可使用扁平坐标，避免嵌套列表转换和坐标副本。
flat = polygon_area_batch(coords=coordinate_array, offsets=offset_array)
```

### 验证与性能

```bash
python3 -m pytest -q
python3 benchmark.py
```

本机基准（8000 个 25 顶点多边形，共 20 万坐标点）约为逐顶点高精度参考路径的
14 倍，要求为至少 8 倍。扁平坐标路径的临时空间由少量逐多边形迭代器和有界
输出数组构成，基准峰值增量低于坐标数组的 5%。
