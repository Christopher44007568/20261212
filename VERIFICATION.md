# Verification Record

Command:

```bash
./run_acceptance.sh
```

Latest result: exit code `0`; 11 `unittest` cases passed; all five requirement
gates in `acceptance.py` passed. Machine-readable evidence:

- `artifacts/pmf-acceptance-report.json`
- `artifacts/run-acceptance-final.log`
- `artifacts/unit-test-output.txt`
- `artifacts/benchmark-report.json`
- `artifacts/run-benchmark-latest.log`

## Accuracy

The acceptance fixture replays 2,320 mixed records against an independent
60-digit Decimal PMF trajectory. Latest measured maxima:

- Final factor absolute difference: `1.11e-16`
- Event score absolute difference: `6.22e-15`
- Objective relative difference: `1.98e-15`
- Entity version mismatches: `0`
- Native C versus pure-Python factor difference: `1.39e-17`
- High-performance C batch path versus Decimal factor difference: about
  `2.03e-15` in an additional 2,503-record probe

The required threshold is `1e-6`; the implementation is roughly ten orders of
magnitude tighter on these fixtures.

## Shards and recovery

- Three shard permutations and an empty shard match the corresponding
  high-precision replay.
- CLI recovery from a stage-one checkpoint followed by a tail shard and a
  replayed 300-record shard matched a continuous run:
  - final model version: `800`
  - unique pairs: `800`
  - factor maximum absolute difference: `0.0`
  - SHA-256 state digest equal: `true`
  - replayed shard: `300 received`, `0 accepted`, `300 duplicates`
- Checkpoint loader rejects duplicate user/item rows, duplicate pair ledgers,
  empty entity IDs, missing referenced entities, version mismatch, and digest
  mismatch.

## Throughput and residency

`./run_benchmark.sh` latest 5-trial run with 500,000 unique ratings, 100,000
users, 100,000 items, and rank 4:

- rates: `[819073, 842483, 813740, 756419, 877201]` updates/s
- median: `819,073` updates/s
- minimum: `756,419` updates/s
- gate: `500,000` updates/s

The hot path includes UTF-8 identity mapping, open-addressing pair
deduplication, monotonic entity versions, regularization accumulation, and the
PMF SGD update. State slots correspond to active entities; sparse identifiers
such as `u_9000000001` do not allocate an ID-range matrix. Unknown prediction
queries do not create registry or kernel state.

## Reproduction

```bash
./build_native.sh
./run_tests.sh
./run_acceptance.sh
./run_benchmark.sh
python3 -m pmf_training.cli --demo --output-dir artifacts/demo
```
