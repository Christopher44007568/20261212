"""Public report objects and deterministic best-lag selection."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from .confidence import ConfidenceAssessment, assess_lag
from .engine import RawLagResult
from .prepare import PreparedPair
from .selection import SelectionCandidate, choose_best_lag, selection_metadata
from .times import TimeGrid

SCHEMA = "cross-lag-audit-result/v1"


@dataclass
class LagScanItem:
    lag: int
    coefficient: float | None
    effective_overlap_count: int
    matched_time_point_count: int
    state: str
    confidence: ConfidenceAssessment
    sample_range: dict[str, Any]
    lag_seconds: float | None

    @property
    def correlation(self) -> float | None:
        return self.coefficient

    @property
    def confidence_status(self) -> str:
        return self.confidence.confidence_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "lag": self.lag,
            "lag_seconds": self.lag_seconds,
            "coefficient": self.coefficient,
            "correlation": self.coefficient,
            "effective_overlap_count": self.effective_overlap_count,
            "overlap_count": self.effective_overlap_count,
            "matched_time_point_count": self.matched_time_point_count,
            "state": self.state,
            "confidence_status": self.confidence.confidence_status,
            "confidence": self.confidence.to_dict(),
            "sample_range": self.sample_range,
        }


@dataclass
class LagScanReport:
    status: str
    schema: str
    time_mode: str
    lag_unit: str
    tick_seconds: float | None
    grid_origin_seconds: float | None
    lag_min: int
    lag_max: int
    duplicate_policy: str
    backend: str
    lags: list[LagScanItem] = field(default_factory=list)
    best_lag: int | None = None
    best_coefficient: float | None = None
    best_abs_coefficient: float | None = None
    best_confidence_status: str = "unavailable"
    best_selection: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        return iter(self.lags)

    def __len__(self) -> int:
        return len(self.lags)

    def get(self, lag: int) -> LagScanItem | None:
        for item in self.lags:
            if item.lag == lag:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "time_mode": self.time_mode,
            "lag_unit": self.lag_unit,
            "tick_seconds": self.tick_seconds,
            "grid_origin_seconds": self.grid_origin_seconds,
            "lag_min": self.lag_min,
            "lag_max": self.lag_max,
            "duplicate_policy": self.duplicate_policy,
            "backend": self.backend,
            "lags": [item.to_dict() for item in self.lags],
            "best_lag": self.best_lag,
            "best_coefficient": self.best_coefficient,
            "best_abs_coefficient": self.best_abs_coefficient,
            "confidence_status": self.best_confidence_status,
            "best_confidence_status": self.best_confidence_status,
            "best_selection": self.best_selection,
            "summary": self.summary,
            "verification": self.verification,
        }


def _range_side(
    *,
    index_min: int | None,
    index_max: int | None,
    time_key_min: int | None,
    time_key_max: int | None,
    grid: TimeGrid,
    time_mode: bool,
) -> dict[str, Any]:
    side: dict[str, Any] = {
        "index_start": index_min,
        "index_end": index_max,
        "index_count": None
        if index_min is None or index_max is None
        else index_max - index_min + 1,
    }
    if time_mode:
        side.update(
            {
                "time_tick_start": time_key_min,
                "time_tick_end": time_key_max,
                "time_seconds_start": grid.time_seconds(time_key_min) if time_key_min is not None else None,
                "time_seconds_end": grid.time_seconds(time_key_max) if time_key_max is not None else None,
                "time_unit": "seconds",
                "tick_seconds": str(grid.tick_seconds) if grid.tick_seconds is not None else None,
            }
        )
    else:
        side.update(
            {
                "time_tick_start": None,
                "time_tick_end": None,
                "time_seconds_start": None,
                "time_seconds_end": None,
                "time_unit": "sample_index",
            }
        )
    return side


def build_sample_range(raw: RawLagResult, pair: PreparedPair) -> dict[str, Any]:
    grid = pair.grid
    return {
        "left": _range_side(
            index_min=raw.x_index_min,
            index_max=raw.x_index_max,
            time_key_min=raw.x_time_min,
            time_key_max=raw.x_time_max,
            grid=grid,
            time_mode=pair.time_mode,
        ),
        "right": _range_side(
            index_min=raw.y_index_min,
            index_max=raw.y_index_max,
            time_key_min=raw.y_time_min,
            time_key_max=raw.y_time_max,
            grid=grid,
            time_mode=pair.time_mode,
        ),
    }


def select_best(items: list[LagScanItem]) -> tuple[LagScanItem | None, dict[str, Any]]:
    evaluable = [item for item in items if item.coefficient is not None]
    if not evaluable:
        return None, selection_metadata(None, 0)

    candidates = [
        SelectionCandidate(
            lag=item.lag,
            strength=abs(item.coefficient or 0.0),
            overlap_count=item.effective_overlap_count,
        )
        for item in evaluable
    ]
    decision = choose_best_lag(candidates)
    assert decision is not None
    best = next(item for item in evaluable if item.lag == decision.lag)
    selection = selection_metadata(decision, len(evaluable))
    group_lags = [
        candidate.lag
        for candidate in candidates
        if candidate.strength >= decision.strength - 1e-12
    ]
    selection["equivalent_lags"] = sorted(group_lags)
    selection["selected_by_overlap"] = decision.overlap_count
    return best, selection


def _median_positive_delta_seconds(stream) -> float | None:
    times = getattr(stream, "time_seconds", None)
    if not times:
        return None
    deltas = [
        float(current - previous)
        for previous, current in zip(times, times[1:])
        if current > previous
    ]
    if not deltas:
        return None
    return statistics.median(deltas)


def build_report(
    pair: PreparedPair,
    raw_results: list[RawLagResult],
    *,
    lag_min: int,
    lag_max: int,
    duplicate_policy: str,
    backend: str,
    alpha: float,
) -> LagScanReport:
    items: list[LagScanItem] = []
    for raw in raw_results:
        assessment = assess_lag(
            kernel_state=raw.state,
            overlap_count=raw.overlap_count,
            coefficient=raw.coefficient,
            alpha=alpha,
        )
        lag_seconds = pair.grid.lag_seconds(raw.lag) if pair.time_mode else None
        items.append(
            LagScanItem(
                lag=raw.lag,
                coefficient=raw.coefficient,
                effective_overlap_count=raw.overlap_count,
                matched_time_point_count=raw.matched_time_point_count,
                state=raw.state,
                confidence=assessment,
                sample_range=build_sample_range(raw, pair),
                lag_seconds=lag_seconds,
            )
        )

    best, selection = select_best(items)
    total_pairs = sum(item.effective_overlap_count for item in items)
    evaluable = [item for item in items if item.coefficient is not None]
    zero_overlap = [item for item in items if item.effective_overlap_count == 0]
    constant_lags = [
        item for item in items if item.state in {"constant_left", "constant_right"}
    ]

    if pair.left.raw_count == 0 or pair.right.raw_count == 0:
        status = "empty_input"
    elif not evaluable:
        if len(zero_overlap) == len(items):
            status = "no_overlap"
        elif constant_lags and len(constant_lags) == len(items):
            status = "constant_columns"
        else:
            status = "insufficient_evidence"
    else:
        status = "ok"

    grid = pair.grid
    summary = {
        "requested_lag_count": len(items),
        "evaluable_lag_count": len(evaluable),
        "zero_overlap_lag_count": len(zero_overlap),
        "constant_overlap_lag_count": len(constant_lags),
        "total_aligned_pairs": total_pairs,
        "maximum_effective_overlap": max((item.effective_overlap_count for item in items), default=0),
        "minimum_positive_effective_overlap": min(
            (item.effective_overlap_count for item in items if item.effective_overlap_count > 0),
            default=None,
        ),
        "active_lag_state_count": len(items),
        "state_complexity": "O(lag_count)",
    }
    verification = {
        "time_identity_checks": pair.left.raw_count + pair.right.raw_count,
        "timestamped_observations": (
            pair.left.raw_count + pair.right.raw_count if pair.time_mode else 0
        ),
        "common_tick_seconds": float(grid.tick_seconds) if grid.tick_seconds is not None else None,
        "grid_origin_seconds": float(grid.origin_seconds) if grid.origin_seconds is not None else None,
        "left_median_positive_delta_seconds": _median_positive_delta_seconds(pair.left),
        "right_median_positive_delta_seconds": _median_positive_delta_seconds(pair.right),
        "left_duplicate_time_identities": pair.left.duplicate_identity_count,
        "right_duplicate_time_identities": pair.right.duplicate_identity_count,
        "left_duplicate_extra_observations": pair.left.duplicate_extra_count,
        "right_duplicate_extra_observations": pair.right.duplicate_extra_count,
        "invalid_observations": pair.left.invalid_count + pair.right.invalid_count,
        "scale_identity_verified": pair.time_mode,
        "time_point_identity_verified": pair.time_mode,
        "backend": backend,
    }

    return LagScanReport(
        status=status,
        schema=SCHEMA,
        time_mode="timestamp" if pair.time_mode else "sample_index",
        lag_unit="common_tick" if pair.time_mode else "sample_index",
        tick_seconds=float(grid.tick_seconds) if grid.tick_seconds is not None else None,
        grid_origin_seconds=float(grid.origin_seconds) if grid.origin_seconds is not None else None,
        lag_min=lag_min,
        lag_max=lag_max,
        duplicate_policy=duplicate_policy,
        backend=backend,
        lags=items,
        best_lag=best.lag if best is not None else None,
        best_coefficient=best.coefficient if best is not None else None,
        best_abs_coefficient=abs(best.coefficient) if best is not None and best.coefficient is not None else None,
        best_confidence_status=best.confidence_status if best is not None else "unavailable",
        best_selection=selection,
        summary=summary,
        verification=verification,
    )
