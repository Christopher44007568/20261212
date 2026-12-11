# 折线批量统计 (polyline batch statistics)

Streaming batch statistics for polyline coordinate files. The scanner never
materializes the coordinate array, so its auxiliary memory is a fixed stream
buffer independent of input size.

## Build and run

```sh
make            # build/polystat and build/bench
make test       # correctness suite against a Decimal high-precision oracle
make bench      # 8x throughput gate and < 5% auxiliary-space gate
```

```sh
build/polystat [--json|--text] <directory>
```

Every `*.plb` file in the directory is processed in sorted filename order.
Files with other suffixes are ignored. An empty directory produces a valid
document with zero counts.

## Batch file format

Little-endian binary, version 1.

```
magic       8 bytes  "PLBPOLY1"
repeated block:
  id            u64  polyline identity (ids may repeat across batches)
  point_count   u64  0 is a legal empty polyline
  points        point_count * (f64 x, f64 y)
```

A point is invalid when either coordinate is non-finite (`NaN` or
`+-infinity`), detected with `isfinite` on the raw decoded bytes. A
non-finite coordinate is never replaced with zero.

## Semantics

- A segment counts as valid only when both endpoints are finite. The finite
  segments on either side of an invalid point are both retained; invalid
  coordinates never silently delete neighboring segments.
- Duplicate finite points produce a valid zero-length segment that is kept.
- Total length uses compensated (Kahan) summation of `hypot(dx, dy)`.
- Each block starts from zeroed counters and accumulators. An empty or
  single-point polyline cannot inherit length, segment counts, or identity
  state from an earlier batch, even when ids repeat.
- Tail status is `empty` for zero points, otherwise `finite` or
  `non_finite` based on the last point.
- Invalid-point range reports `first_invalid` / `last_invalid` indices, or
  `null` when all points are finite, plus the invalid-point total.

## Output

JSON output contains one record per polyline with identity (`id`),
`point_count`, `total_length`, `valid_segments`, `invalid_points`,
`first_invalid`, `last_invalid`, and `tail`, followed by directory-level
totals including `batch_files`, `polyline_count`, `total_length_aggregate`,
and `non_finite_tails`. `--text` emits the same data as line text.

## Correctness reference

`tests/plb_io.py` computes the oracle with 80-digit `Decimal` arithmetic.
The C output is compared with tolerances `rel=1e-10`, `abs=1e-12`; on the
adversarial 20k-segment workload the compensated sum matches the Decimal
result to the last printed digit.

## Performance gates

- Throughput compares the fused buffered batch scanner (`src/scanner.c`)
  against a naive per-segment path (`src/naive.c`) that issues one unbuffered
  16-byte `read` per coordinate record and invokes a non-inlined helper per
  segment. Both paths return identical `PolyStats`. Measured worst-case
  speedup on the benchmark workload is roughly 22x (gate 8x).
- Auxiliary space is the fixed 64 KiB `BufReader` buffer plus constant
  per-block state, about 1.6% of the coordinate array on the benchmark
  workload and shrinking further as inputs grow (gate < 5%).

## Error handling

Bad magic, truncated blocks, and unreadable files fail with a non-zero exit
and a stderr message. A missing directory exits with status 2.
