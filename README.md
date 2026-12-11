# 20261212

Repository initialized for 20261212.

## Gini concentration

`gini_concentration.py` implements an exact Gini concentration tracker for
sharded record streams. When resources concentrate in a few objects,
dropping shard tails biases the coefficient downward, so the tracker keeps
an exact value histogram instead of truncating. State grows with the number
of distinct values, not with the number of records.

```python
from gini_concentration import GiniConcentration

tracker = GiniConcentration()
tracker.add_shard([("obj-a", 10.0), ("obj-b", 0.5)])
tracker.add_shard([("obj-c", 10.0)])
result = tracker.result()
```

`result()` returns:

- `coefficient` — exact Gini coefficient (`None` for an empty sample, and
  for signed values summing to zero where it is undefined).
- `n` — effective sample count.
- `sort_boundary` — `{"lower": min, "upper": max}` of the exact sorted
  order (`None` when empty). Two samples with the same coefficient but
  different boundaries are different results.
- `tail_identity` — ids of the objects tied at the upper boundary.
- `status` — `"ok"`, `"empty"`, `"all_zero"` or `"negative_input"`.
  Empty samples are never reported as all-zero, and negative values are
  flagged while still included in the exact computation.

Uniform positive scaling of all values leaves the coefficient unchanged,
and any sharding of the same records yields the same result as a single
pass.

## Verification

```
python3 -m unittest test_gini_concentration
python3 benchmark.py
```

The tests compare the tracker against `reference_result`, an independent
brute-force implementation that fully sorts the expanded sample, across
empty, all-zero, single-value, duplicate-heavy, negative and sustained
sharding cases. The benchmark requires at least 1.5 million records per
second.
