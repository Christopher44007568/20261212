"""High-level audit report construction."""

from __future__ import annotations

from typing import Any, Sequence

from .engine import count_pair_tally
from .identity import normalize_identities
from .interval import sample_bootstrap_interval
from .model import SCHEMA_VERSION, Record, ScoreDirection, Interval


DIRECTION_LABELS = {
    ScoreDirection.RISK: "higher_score_predicts_earlier_event",
    ScoreDirection.SURVIVAL: "higher_score_predicts_later_event",
}


def _coerce_direction(score_direction: ScoreDirection | str) -> ScoreDirection:
    if isinstance(score_direction, ScoreDirection):
        return score_direction
    return ScoreDirection(score_direction)


def audit_records(
    records: Sequence[Record] | list[Record],
    *,
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    score_tie_tolerance: float = 0.0,
    on_conflict: str = "error",
    compute_interval: bool = True,
    confidence_level: float = 0.95,
    bootstrap_samples: int = 1000,
    bootstrap_seed: int = 50063,
    include_pair_checksum: bool = False,
    include_interval_detail: bool = True,
) -> dict[str, Any]:
    """Resolve identities, count all pair classes and build the JSON report."""

    direction = _coerce_direction(score_direction)
    ledger = normalize_identities(records, on_conflict=on_conflict)
    tally = count_pair_tally(
        ledger.unique_records,
        score_direction=direction,
        score_tie_tolerance=score_tie_tolerance,
    )

    interval: Interval | None = None
    if compute_interval:
        interval = sample_bootstrap_interval(
            ledger.unique_records,
            confidence_level=confidence_level,
            bootstrap_samples=bootstrap_samples,
            seed=bootstrap_seed,
            score_direction=direction,
            score_tie_tolerance=score_tie_tolerance,
        )

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "ok",
        "direction": DIRECTION_LABELS[direction],
        "score_direction": direction.value,
        "score_tie_tolerance": score_tie_tolerance,
        "input_record_count": ledger.raw_record_count,
        "effective_sample_count": ledger.effective_sample_count,
        "duplicate_record_count": ledger.exact_duplicate_record_count,
        "identity_conflict_policy": ledger.policy,
        "identity_conflict_count": len(ledger.conflicts),
        "quarantined_identity_count": len(ledger.quarantined_identities),
        **tally.to_dict(),
        "index": tally.index(),
        "index_high_precision": tally.index_high_precision(),
        "pair_accounting_reconciled": tally.reconciled,
    }

    if ledger.conflicts:
        report["identity_conflicts"] = ledger.conflicts
    if ledger.quarantined_identities:
        report["quarantined_identities"] = ledger.quarantined_identities

    if interval is not None:
        report["confidence_interval"] = [interval.lower, interval.upper]
        report["interval_method"] = interval.method
        report["interval_bootstrap_samples"] = interval.bootstrap_samples
        report["interval_valid_bootstrap_samples"] = interval.valid_bootstrap_samples
        report["interval_seed"] = interval.seed
        if include_interval_detail:
            report["interval"] = interval.to_dict()
    else:
        report["confidence_interval"] = None
        report["interval_method"] = "disabled"

    if include_pair_checksum:
        from .identity import pair_identity_checksum
        from .engine import iter_comparable_pairs

        report["pair_identity_checksum"] = pair_identity_checksum(
            iter_comparable_pairs(
                ledger.unique_records,
                score_direction=direction,
                score_tie_tolerance=score_tie_tolerance,
            )
        )
        report["pair_identity_checksum_algorithm"] = "fnv1a64-canonical-event-pairs-v1"

    return report
