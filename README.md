# 20261212

Repository initialized for 20261212.

## 批量十进制量化（batch_quantize）

`batch_quantize.py` 对一批浮点值做十进制定点量化：对每个值 `x` 计算精确
十进制乘积 `P = x * 10**ndigits`（`x` 的二进制浮点值的精确十进制展开），
并按 round-half-even（银行家舍入）取整。

### 输出（`QuantizeResult`）

| 字段 | 含义 |
| --- | --- |
| `integers` | 量化整数（int64）；错误位置为 0 |
| `directions` | 舍入方向：+1 向上、-1 向下、0 恰好；错误位置为 0 |
| `remainders` | 精确余数 `P - q` 的 float64；错误位置为 NaN；零余数规范化为 `+0.0`（负零不会泄漏 `-0.0`） |
| `remainder_state` | 本批非错误余数的精确和（`math.fsum`）；只由当前批决定，空批恒为 `0.0` |
| `coverage` | 非错误量化整数的 `(min, max)`；空批为 `None` |
| `errors` | 无法量化的下标（非有限输入、超出 int64），升序 |

### 接口

```python
from batch_quantize import quantize_batch, quantize_reference, BatchQuantizer

r = quantize_batch([2.675, -0.0, 0.5, 1e300], 2)
# integers=[267, 0, 50, 0], directions=[-1, 0, 0, 0], errors=[3]

q = BatchQuantizer(3)          # 只保存配置，不在批间携带任何状态
ra = q.quantize(batch_a)
re = q.quantize([])            # 空批：remainder_state == 0.0, coverage is None
rb = q.quantize(batch_b)       # 与全新调用结果逐位一致
```

### 精确性

* `quantize_reference` 是逐值精确参考路径（`decimal`，1500 位精度）。
* `quantize_batch` 在 `0 <= ndigits <= 22` 时用向量化误差自由变换
  （Dekker TwoProd / Knuth TwoSum），乘积、余数及其符号均精确；无法证明
  精确的元素（舍入边界、极大/极小值、非有限输入）自动回退到逐值精确
  计算。两条路径对每个元素逐位一致（测试含随机位模式、nextafter 边界、
  极值、尾项、跨批调用）。
* `ndigits` 超出 `[0, 22]` 时整批走精确逐值路径，结果同样一致。

### 性能

```bash
python3 benchmark.py            # n=1_000_000, ndigits=4
python3 -m pytest test_batch_quantize.py -q
```

本机实测：吞吐约为逐值路径的 55–60 倍（要求 ≥8 倍）；分块处理使额外内存
有界（约 0.5 MiB 临时块缓冲），实测为输出数组的 0.00%（要求 <10%）。
