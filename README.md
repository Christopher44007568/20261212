# Scale Audit

`scale-audit` is a dependency-free Python 3.10+ package for internal-consistency audits of multi-item scales. It keeps reverse-item identity and item version stable across shards, recovery snapshots, and reordered batches.

The audit outputs reverse-item identities and versions, the full item covariance matrix after reverse coding, item and total variances, the number of valid unique questionnaires, and Cronbach alpha when the statistic is defined.

## Statistical contract

Item identity is the tuple `(item_id, version, reverse, scale_min, scale_max, transform)`. Changing the version or reverse meaning changes the identity fingerprint even when the numeric coefficient happens to be close.

For a reverse item using the conventional reverse coding transform,

```text
scored = scale_min + scale_max - raw_score
```

A reverse item without an explicit range uses `1..5`. A global range supplied to the API or CLI applies to every item.

The canonical coefficient is Cronbach alpha on complete questionnaires.

```text
alpha = k / (k - 1) * (1 - sum(item_sample_variance) / total_sample_variance)
```

The canonical covariance matrix uses sample covariance with `ddof=1`. The report also includes the population covariance matrix with `ddof=0`. Total variance is the sample variance of the sum of the catalog-ordered scored items. The implementation accumulates exact integer sufficient statistics for integer ratings and converts the final ratios to floating point. Float ratings use the same pairwise sufficient-statistic path.

Questionnaire handling is explicit.

- A questionnaire with any missing required rating is excluded from the coefficient. Missing values are never filled, averaged, or merged from another shard.
- Explicit `questionnaire_id`, `submission_id`, `response_id`, or `id` values identify questionnaires. Exact repeated records are collapsed once.
- The same questionnaire ID with different scores or item versions raises `DuplicateQuestionnaireError` or `ItemVersionConflictError`.
- Records without an ID are treated as separate questionnaires.
- Shard order and chunk size do not change the statistical report because all pair sums are commutative and the output item order is the catalog order.

Undefined coefficients are represented by JSON `null` and a distinct status.

| Situation | Status | Coefficient |
| --- | --- | --- |
| No items | `empty_items` | `null` |
| One item | `single_item` | `null` |
| No complete questionnaire | `no_valid_questionnaires` | `null` |
| One complete questionnaire | `insufficient_valid_questionnaires` | `null` |
| Total score variance is zero | `zero_total_variance` | `null` |
| At least two items and two complete questionnaires with varying total | `ok` | Cronbach alpha |

A scale containing a constant item among otherwise varying items still computes alpha over the retained catalog. The constant item IDs are reported in `constant_item_ids` and a warning explains that the item contributes zero variance and covariance. An all-constant scale has zero total variance and no alpha.

## Run the tests

```bash
./run_tests.sh
```

or

```bash
python3 -m unittest discover -s tests -v
```

The suite contains 20 unittest cases. It includes hand-computed covariance and alpha values, every required boundary, shuffled and chunked equivalence, snapshot recovery, JSON/JSONL/CSV CLI behavior, and 80 deterministic randomized configurations compared with an independent 60-digit Decimal reference. A performance contract checks the 800,000 ratings-per-second gate.

## Performance benchmark

The default benchmark processes 100,000 unique questionnaires, 20 items, and 10,000 exact duplicate records. That is 2,200,000 raw rating cells. The timed path includes reverse identity checks, item version checks, questionnaire fingerprinting and deduplication, 190 item-pair accumulators, covariance construction, and report creation.

```bash
python3 benchmark.py
```

The saved report is [benchmark-report.json](artifacts/benchmark-report.json). The latest recorded run had five iteration throughputs of approximately 974,771, 1,049,206, 1,054,654, 1,046,812, and 1,099,536 ratings per second. The median was 1,049,206 ratings per second and the slowest iteration was 974,771, both above the 800,000 gate.

The streaming statistical state is `O(k²)` because it stores one product sum for each item pair plus `O(k)` item sums and minima/maxima. Questionnaire ID fingerprints are stored separately for duplicate detection and use `O(N)` identity state.

## Command-line usage

Audit a JSON payload from standard input.

```bash
python3 -m scale_audit --format json <<'JSON'
{
  "items": [
    "I1",
    {"item_id": "R2", "version": "v2", "reverse": true},
    "I3"
  ],
  "questionnaires": [
    {"questionnaire_id": "q1", "responses": {"I1": 1, "R2": 5, "I3": 3}},
    {"questionnaire_id": "q2", "responses": {"I1": 2, "R2": 4, "I3": 4}},
    {"questionnaire_id": "q3", "responses": {"I1": 3, "R2": 4, "I3": 5}},
    {"questionnaire_id": "q4", "responses": {"I1": 4, "R2": 3, "I3": 6}},
    {"questionnaire_id": "q5", "responses": {"I1": 5, "R2": 3, "I3": 7}}
  ]
}
JSON
```

The key result is

```json
{
  "status": "ok",
  "coefficient_name": "cronbach_alpha",
  "coefficient": 0.9554140127388535,
  "reverse_item_ids": ["R2"],
  "valid_questionnaire_count": 5,
  "total_variance": 15.7
}
```

Read a CSV file and mark a reverse column.

```bash
python3 -m scale_audit survey.csv --reverse-item R2
```

Read JSONL shards, where each line is a questionnaire or a shard envelope.

```bash
python3 -m scale_audit shards.jsonl --format jsonl \
  --items catalog.json \
  --reverse-item R2 \
  --scale-min 1 \
  --scale-max 5
```

Write the report to a file with `--output report.json`. Identity conflicts, invalid scores, and malformed input return exit code 2 and a JSON error on stderr.

## Python API

```python
from scale_audit import audit_scale, reference_audit

items = [
    "I1",
    {"item_id": "R2", "version": "v2", "reverse": True},
    "I3",
]

records = [
    {"questionnaire_id": "q1", "responses": {"I1": 1, "R2": 5, "I3": 3}},
    {"questionnaire_id": "q2", "responses": {"I1": 2, "R2": 4, "I3": 4}},
]

report = audit_scale(records, items=items)
reference = reference_audit(records, items=items)

print(report.coefficient)
print(report.item_covariance)
print(report.reverse_item_ids)
```

For sharded recovery, feed shards in any order.

```python
from scale_audit import ScaleAuditor

auditor = ScaleAuditor(items)
auditor.feed_shard(shard_1)
snapshot = auditor.snapshot()

restored = ScaleAuditor.from_snapshot(snapshot, expected_items=items)
restored.feed_shard(shard_2)
report = restored.finish()
```

The snapshot contains the verified item catalog, pair accumulators, counters, and questionnaire fingerprints. Restoring uses the catalog stored in the snapshot. Passing a different `expected_items` catalog raises `ItemVersionConflictError`. A tampered snapshot fingerprint is rejected.

## Input shapes

Item catalogs accept item ID strings, mappings such as `{"item_id": "R2", "version": "v2", "reverse": true}`, `ItemIdentity` objects, or a mapping from item ID to specification. `reverse_item_ids` can add reverse flags to simple item ID lists.

Questionnaire records accept catalog-ordered arrays, mappings with `responses`/`scores`/`ratings`, or mappings whose keys are item IDs directly. Shards accept lists of records or envelopes containing `questionnaires`, `records`, `rows`, or `data`.

## Directory layout

```text
scale_audit/
  __init__.py          Public API
  catalog.py           Item identity, version normalization, reverse coding
  errors.py            Typed validation and identity errors
  input.py             JSON/CSV-like record and shard normalization
  models.py            Serializable report model
  core.py              Streaming O(k²) auditor, snapshots, alpha computation
  reference.py         Independent 60-digit Decimal whole-batch oracle
  cli.py               JSON, JSONL, and CSV command line
  __main__.py          python -m scale_audit entry point
tests/
  test_scale_audit.py   Boundary, identity, recovery, differential, and CLI tests
  test_performance_contract.py
benchmark.py           Throughput and memory benchmark with JSON report
run_tests.sh           Test runner
pyproject.toml         Standard-library-only package metadata
artifacts/             Test logs and benchmark report
```
