# Probabilistic Matrix Factorization Training

This repository delivers a dependency-free Python PMF training feature with a
C11 hot path, a pure-Python float64 fallback, a Decimal high-precision oracle,
versioned entity state, idempotent pair deduplication, atomic checkpoints, and
shard replay/recovery tooling.

## Contract

The model is bias-aware probabilistic matrix factorization:

```text
score(u, i) = mu + bias_u + bias_i + factor_u . factor_i
```

Each accepted unique `(user_id, item_id)` rating performs one deterministic
SGD step. Both latent sides use the old opposite factor when computing updates:

```text
error = rating - score_before
factor_u += lr * (error * factor_i - lambda_factor * factor_u)
factor_i += lr * (error * factor_u - lambda_factor * factor_i)
bias_u   += lr * (error - lambda_bias * bias_u)
bias_i   += lr * (error - lambda_bias * bias_i)
```

When `global_mean` is `None`, `mu` is the deterministic recursive mean of
accepted ratings. New entities receive reproducible FNV/LCG initial factors
derived from their stable ID, side, rank, and seed. An unknown prediction never
creates a user or item state; it returns the baseline plus any known bias when
only one side is active.

The objective emitted at shard/checkpoint boundaries is:

```text
J = 0.5 * sum((rating - score)^2)
  + 0.5 * lambda_factor * (sum(||factor_u||^2) + sum(||factor_i||^2))
  + 0.5 * lambda_bias * (sum(bias_u^2) + sum(bias_i^2))
```

## Quick start

```bash
./build_native.sh
./run_tests.sh
./run_acceptance.sh
./run_benchmark.sh

python3 -m pmf_training.cli --demo --output-dir artifacts/demo
```

The native shared object is already built under
`pmf_training/native/libpmf_core.so`; `_native.py` rebuilds it automatically
when absent. The package only requires the Python standard library and a C
compiler for the optional acceleration. If the native library cannot be loaded,
`PMFTrainer(PMFConfig(use_native=True))` falls back to the same float64 update
order in `pmf_training/python_kernel.py`.

## Training shards

Supported inputs are JSONL, JSON arrays/`{"records": [...]}`, and CSV/TSV with
aliases such as `user_id|user|uid`, `item_id|item|iid`, and
`rating|score|value`.

```bash
python3 -m pmf_training.cli \
  data/shard-00.jsonl data/shard-01.jsonl \
  --output-dir artifacts/pmf-run \
  --rank 4 --learning-rate 0.025 --seed 20261212

python3 -m pmf_training.cli \
  --resume artifacts/pmf-run/checkpoint.json \
  data/tail.jsonl data/replayed-shard-00.jsonl \
  --output-dir artifacts/pmf-recovered \
  --no-sort-shards
```

By default CLI paths are sorted so permuting command-line file order does not
change the canonical replay order. Use `--no-sort-shards` to preserve an
explicit shard manifest order. Empty files/shards do not advance model version
or create entities. Empty/`None` IDs and non-finite ratings are counted as
invalid and do not mutate state.

## Python API

```python
from pmf_training import PMFTrainer, PMFConfig

config = PMFConfig(
    rank=4,
    learning_rate=0.025,
    factor_regularization=0.02,
    bias_regularization=0.02,
    seed=20261212,
)
trainer = PMFTrainer(config)

result = trainer.update_rating("u-1", "i-7", 4.2, include_factors=True)
print(result.score_before, result.score_after)
print(result.user_version, result.item_version, result.regularization)
print(trainer.predict("u-1", "i-8"))

trainer.save_checkpoint("artifacts/checkpoint.json")
restored = PMFTrainer.load_checkpoint("artifacts/checkpoint.json")
```

`apply_rating` also accepts dictionaries and `(user, item, rating)` tuples.
Repeated `(user, item)` pairs are deduplicated against the checkpoint-backed
ledger. Exact replays return `accepted=False, duplicate=True` and leave all
factors and versions unchanged. Conflicting ratings keep the first accepted
rating under `conflict_policy="keep_first"`; use `conflict_policy="error"` to
fail the batch instead.

For bulk numeric/shard throughput, `FastPMFTrainer` calls the hash-table C
ingestor directly. It performs string identity mapping, pair deduplication,
entity version increments, and the same PMF SGD rule in one native batch:

```python
from pmf_training import FastPMFTrainer, PMFConfig

fast = FastPMFTrainer(PMFConfig(rank=4))
report = fast.ingest(user_ids, item_ids, ratings)
print(report.to_dict())
```

## Outputs

A CLI run writes:

- `trajectory.jsonl`: one event per record with pre/post score, residual,
  both affected factor vectors, regularizer, user/item versions, creation flags,
  duplicate/invalid reason, and sequence.
- `factors.json`: final both-side factors, biases, versions, update counts,
  objective components, counts, config, and SHA-256 state digest.
- `entity_versions.jsonl`: one stable row per active user/item with factors and
  monotonic entity version.
- `objective.json`: final data loss, factor/bias regularization, and total
  objective.
- `shard-reports.json`: per-shard received/accepted/duplicate/invalid counters,
  timing, throughput, objective, and checkpoint path.
- `checkpoint.json`: atomic recovery snapshot plus the unique-pair ledger and
  digest.
- `run-summary.json`: backend, paths, counts, integrity result, and digest.

Checkpoint writes use a temporary file, `fsync`, and atomic `os.replace`.
Loading rejects unsupported formats, empty/duplicate entity IDs, duplicate pair
ledgers, missing referenced entities, version/count mismatch, and digest
mismatch. There is no blank-state merge or second user-factor table.

## Verification and performance

`./run_acceptance.sh` builds the kernel, runs 10 `unittest` cases, and executes
`acceptance.py`. The machine-readable result is
`artifacts/pmf-acceptance-report.json`; the latest run logs are
`artifacts/acceptance-run.log` and `artifacts/unit-test-output.txt`.

The acceptance fixture covers 2,320 mixed records with random pair collisions,
exact repeats, sparse one-rating entities, empty/`None` identifiers, three
shard permutations, empty shards, CLI checkpoint recovery, and a replayed old
shard. Observed differential errors against the 60-digit Decimal trajectory are
around `1e-16` for factors/scores and `1e-15` for objective relative difference,
far below the required `1e-6` gate. CLI recovery versus a continuous run produced
identical factors and digest; 300 replayed pairs were counted as zero new
updates.

The benchmark in `artifacts/benchmark-report.json` uses 500,000 unique ratings,
100,000 users, 100,000 items, rank 4, five warmed trials, and includes C hash
deduplication and version updates. The latest scripted run on this 20-core
container reported rates `[819073, 842483, 813740, 756419, 877201]`, median
`819,073` updates/s and minimum `756,419` updates/s. The final
`run_acceptance.sh` embedded three-trial gate in the final rerun reported rates
`[851393, 889821, 872066]`; the gate is `500,000` and requires the median and
all but one trial to pass.

## Layout

- `pmf_training/engine.py`: canonical versioned trainer, ledger, snapshots, checkpoint.
- `pmf_training/native/pmf_core.c`: index-based float64 PMF kernel and objective.
- `pmf_training/native/pmf_fast.c`: hash-mapped bulk ingestion/deduplication kernel.
- `pmf_training/_native.py` and `pmf_training/fast.py`: ctypes bindings and wrappers.
- `pmf_training/python_kernel.py`: readable same-order fallback kernel.
- `pmf_training/reference.py`: independent Decimal high-precision oracle.
- `pmf_training/inputs.py` and `pmf_training/cli.py`: shard readers and command line.
- `tests/test_pmf.py`: unit, recovery, backend parity, and CLI tests.
- `acceptance.py`: requirement-level differential and operational gates.
- `benchmark.py`: reproducible throughput and memory/context report.
