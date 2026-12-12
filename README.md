# 20261212

Repository initialized for 20261212.

## Funnel audit

`funnel_audit.py` provides a streaming institution funnel audit.

- Each institution keeps only an exact integer numerator, denominator, ID, and optional display name. Long-lived state grows with the number of institutions, not event count.
- Audit output has a deterministic identity order, so shard arrival order cannot change the result sequence.
- `audit()` returns each institution's rate, Wilson precision band around the pooled high-precision reference rate, anomaly direction, valid denominator, numerator, and identity fields.
- Zero-denominator institutions remain in the output with `indeterminate` direction and `None` rate and bounds.
- Identity is keyed by `org_id`. Different IDs with the same display name stay separate, and repeated IDs are never merged by name.
- `audit_reports()` ignores repeated exact `(org_id, numerator, denominator)` rows in one batch. `FunnelAudit.merge()` is intended for disjoint, exactly-once shards.
- All rates and bounds use Python integers and `Decimal` arithmetic. No float values are accumulated, so very large denominators retain exact integer counts.
- The default band is two-sided 95%. Supported confidence levels are 90%, 95%, 99%, 99.8%, and 99.9%.

Run the verification suite with `python3 -m unittest -v`.
