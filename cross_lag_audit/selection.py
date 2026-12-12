"""Deterministic best-lag selection with evidence-aware tie handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


SELECTION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SelectionCandidate:
    lag: int
    strength: float
    overlap_count: int


@dataclass(frozen=True)
class SelectionDecision:
    lag: int
    strength: float
    overlap_count: int
    group_size: int
    tie_state: str

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_lag": self.lag,
            "max_abs_coefficient": self.strength,
            "selected_overlap_count": self.overlap_count,
            "equivalent_group_size": self.group_size,
            "tie_state": self.tie_state,
        }


def choose_best_lag(
    candidates: Sequence[SelectionCandidate],
    *,
    tolerance: float = SELECTION_TOLERANCE,
) -> SelectionDecision | None:
    evaluable = [candidate for candidate in candidates if candidate.strength is not None]
    if not evaluable:
        return None

    max_strength = max(candidate.strength for candidate in evaluable)
    equivalent_group = [
        candidate
        for candidate in evaluable
        if candidate.strength >= max_strength - tolerance
    ]

    # Strongest coefficient first.  Numerically equivalent maxima are resolved
    # by more independent pairs, then a lag closest to zero, then negative lag
    # for the +/- pair.  The ordering is independent of shard submission.
    chosen = min(
        equivalent_group,
        key=lambda candidate: (
            -candidate.overlap_count,
            abs(candidate.lag),
            candidate.lag,
        ),
    )

    if len(equivalent_group) == 1:
        tie_state = "unique"
    elif any(abs(candidate.strength - max_strength) == 0.0 for candidate in equivalent_group):
        tie_state = "exact_or_float_tie_group"
    else:
        tie_state = "precision_tie_group"

    return SelectionDecision(
        lag=chosen.lag,
        strength=chosen.strength,
        overlap_count=chosen.overlap_count,
        group_size=len(equivalent_group),
        tie_state=tie_state,
    )


def selection_metadata(decision: SelectionDecision | None, candidate_count: int) -> dict[str, object]:
    if decision is None:
        return {
            "rule": (
                "max_abs_pearson; within 1e-12 choose largest overlap, "
                "then smallest |lag|, then negative lag"
            ),
            "tolerance": SELECTION_TOLERANCE,
            "tie_state": "no_evaluable_lag",
            "candidate_count": candidate_count,
            "equivalent_group_size": 0,
            "candidate_lags": [],
        }
    return {
        "rule": (
            "max_abs_pearson; within 1e-12 choose largest overlap, "
            "then smallest |lag|, then negative lag"
        ),
        "tolerance": SELECTION_TOLERANCE,
        "tie_state": decision.tie_state,
        "candidate_count": candidate_count,
        "equivalent_group_size": decision.group_size,
        "selected_overlap_count": decision.overlap_count,
        "candidate_lags": [],
    }
