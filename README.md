# kde-dist

Distributed 1-D Gaussian kernel density aggregation in pure stdlib Python
(>= 3.11, no dependencies). Shards ingest in O(n), merge commutatively, and
aggregate to log-space outputs that match a 50-digit `decimal` batch
reference.

## API

```python
from kde_dist import DistributionState, merge, aggregate, snapshot, recover

shard_a = DistributionState(points=[...], weights=[...])   # version 1
shard_b = DistributionState(points=[...], weights=[...])
state = merge(shard_b, shard_a)                            # version 2, any order

result = aggregate(state, queries=[0.0, 1.5], bandwidth=0.4)
result.log_density           # per-query log density (log-sum-exp)
result.total_mass            # fsum(weights): exact, sharding/bandwidth invariant
result.normalized_mass       # 1.0 for non-empty distributions
result.bandwidth_gradient    # per-query d(log density)/d(log bandwidth)
result.active_kernel_ids     # per-query sorted support points above threshold
result.distribution_version  # version this result belongs to

snap = snapshot(state)       # bytes-based, versioned
state2 = recover(snap, current=state)   # refuses to overwrite newer state
```

## Guarantees

- **Mass conservation**: `total_mass` is `math.fsum` over the weights -- the
  correctly rounded exact sum -- so it is bit-identical for any shard
  layout, merge order, or bandwidth.
- **Tail kernels never dropped**: all density/gradient math runs in log
  space; tails degrade to `-inf` contributions instead of vanishing or
  producing `NaN`, even for subnormal bandwidths. `active_kernel_ids` is an
  annotation (default relative-posterior threshold 1e-15), never a
  truncation of the sums.
- **No scale mixing**: every kernel contributes through its own
  `log w_i + log K_h(q - x_i)`; different point/weight/bandwidth scales are
  only ever combined inside log-sum-exp.
- **Order independence**: deferred dedup combines duplicate supports with
  per-group `fsum`; every aggregate scalar is order-independent, so
  out-of-order and incremental merges give identical results.
- **Versioning**: `merge` takes `max(version) + 1`; `recover` rejects stale
  snapshots and `AggregateResult.ensure_fresh` stops old results from
  covering newer distributions.
- **State budget**: persistent state is two `array('d')` buffers + 64 bytes
  metadata = 1.0x the raw active support points (budget: 1.3x).
- **Throughput**: >= 500k support points/second for the full
  shard -> merge -> aggregate pipeline (measured ~900k/s in
  `tests/test_performance.py`).

## Edge cases

Empty distributions yield `-inf` log density, zero mass, zero gradient and
no active kernels. Zero-weight kernels are inert and filtered. Duplicate
supports merge their weights exactly. Invalid inputs (non-finite points or
weights, negative weights, non-positive bandwidth) raise `ValueError`.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

`tests/test_correctness.py` checks every edge case against the 50-digit
`decimal` reference in `kde_dist/reference.py`; `tests/test_performance.py`
enforces the throughput and state-budget gates.
