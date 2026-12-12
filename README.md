# Concordance Audit

Zero-runtime-dependency Python 3.10+ toolkit for auditable survival concordance. It keeps comparability, score direction, identity deduplication, and shard order explicit.

## Pair semantics

For unique samples, each comparable pair is oriented from the earlier observed event:

- Earlier time has an event and the other sample is later: comparable; the later sample may be an event or censored.
- Earlier time is censored: incomparable (`censored_earlier_pairs`).
- Equal time with one event and one censored observation: comparable and counted in `tied_time_pairs`.
- Equal-time event-event and censor-censor pairs: incomparable.
- Score equality within `--tie-tolerance` receives half credit. Default tolerance is exact equality (`0.0`).

For the default `risk` direction, a larger score predicts an earlier event. For `survival`, a larger score predicts a longer outcome; the engine reverses risk orientation without changing pair membership. Censoring is never implicitly concordant. An all-censored cohort returns `comparable_pairs: 0` and `index: null`.

The index uses exact integer arithmetic:

```text
index = (2 * concordant_pairs + tied_score_pairs) / (2 * comparable_pairs)
```

`index_high_precision` renders the rational with 80 significant decimal digits. Pair accounting reconciles every unordered pair:

```text
total_pairs = comparable_pairs
            + censored_earlier_pairs
            + simultaneous_event_event_pairs
            + simultaneous_censored_censored_pairs
```

`pair_accounting_reconciled` is true only when this identity holds.

## Identity and shards

Records sharing an identity are grouped before pairing. Exact repeated rows collapse to one effective sample. Conflicting identities support `error` (default), `first`, `last`, and `quarantine`. Multiple CSV/JSON/JSONL paths are read as shards; sorting by time and canonical identity makes file order, row order, and shard partitioning invariant.

The frozen triplicated case contains 18 raw rows, 6 effective identities, and 9 comparable pairs.

## CLI

```bash
python -m concordance_audit examples/demo_cohort.jsonl --checksum --output artifacts/demo-rebuilt.json

python -m concordance_audit shard-a.jsonl shard-b.jsonl \
  --direction risk \
  --emit-pairs artifacts/comparable-pairs.jsonl \
  --checksum

cat cohort.csv | python -m concordance_audit --stdin --no-ci
```

Important options are `--direction {risk,survival}`, `--tie-tolerance`, `--on-conflict {error,first,last,quarantine}`, `--ci/--no-ci`, `--bootstrap-samples`, `--confidence`, `--seed`, `--output`, `--emit-pairs`, and `--checksum`.

The report includes direction, all exact pair counts, float and high-precision index, `input_record_count`, `effective_sample_count`, `participating_sample_count`, deterministic sample-bootstrap percentile interval, accounting reconciliation, and optional uint64 pair-identity checksum.

## Python API

```python
from concordance_audit import Record, audit_records, iter_comparable_pairs

records = [
    Record("p1", time=1.0, event=True, score=0.9),
    Record("p2", time=2.0, event=False, score=0.4),
]

report = audit_records(records, include_pair_checksum=True)
pairs = list(iter_comparable_pairs(records))
```

`count_pair_tally` is the fast grouped aggregate. `iter_comparable_pairs` streams canonical `ComparablePair` records for JSONL output and checksums. Input aliases cover common English and Chinese field names for identity, time, event/status, and score.

## Verification

```bash
bash run_tests.sh
python scripts/verify_frozen_reference.py
bash scripts/run_checks.sh
```

The 13 unittest contract tests pass under both `python -m unittest` and pytest. The frozen rebuild matches `artifacts/frozen-reference-report.json` for all seven cases, including:

| Case | Comparable pairs | High-precision index |
| --- |---:| --- |
| `all_censored` | 0 | `null` |
| `simultaneous_events` | 3 | `0.333333...333` |
| `same_time_event_censor_and_tied_score` | 2 | `0.75` |
| `mixed_ties_and_tail` | 9 | `0.666666...667` |
| `direction_reversed_cohort` | 3 | `1` under survival direction |
| `random_tied_shard_cohort` | 16,883 | `0.536664099982230646...70917` |
| `triplicated_reordered_identities` | 9 | 18 raw rows / 6 effective samples |

`scripts/crosscheck_sksurv.py` performs an optional exact-count differential against scikit-survival when installed. A separate 2986-case randomized comparison against the retained scikit-survival 0.28 reference also passed.

The benchmark in `artifacts/benchmark-report.json` uses 4096 samples, 256 time points, 32% censoring, and 18% tied-score generation. The latest gated run measured approximately 49M comparable pairs/s for aggregate audit, 1.33M pairs/s for typed canonical pair streaming on 1,420,822 pairs, and 89M pairs/s for the CLI end-to-end path. The gate requires at least 1M pairs/s and exact accounting reconciliation.

## Performance structure

The aggregate engine sorts equal-time groups and uses a Fenwick tree over compressed directional scores for the strictly later risk set. Same-time event-censor scores use local prefix counts. This avoids an N×N matrix and pair-materialization overhead while still counting every incomparable category. The timed audit includes identity normalization and report construction. The streaming path preserves every comparable pair for audit output. State grows with distinct time groups and score ranks rather than the full pair count.

## Layout

- `concordance_audit/`: package, CLI, engine, identity, interval, and IO.
- `tests/`: contract tests and independent O(n²) reference.
- `scripts/`: frozen reference rebuild and optional scikit-survival cross-check.
- `benchmarks/`: throughput and accounting benchmark.
- `examples/demo_cohort.jsonl`: runnable edge-rich cohort.
- `artifacts/`: verification, frozen rebuild, and benchmark outputs.
