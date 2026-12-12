"""Exact bucket state and circular statistics for direction audits.

Angles are normalized to degrees in the half-open interval ``[0, 360)``.
The bucket map is the incremental state.  Sorting its keys and scanning the
wrap gap makes the zero-degree boundary part of the same circular order as
every other adjacent pair, so a cluster crossing zero is not split into two
linear peaks.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "direction-audit/1.0"
DEGREES_PER_CIRCLE = 360.0
RADIANS_PER_DEGREE = math.pi / 180.0

# A resultant length below this is treated as an undefined circular mean.
# The value is far above ordinary floating-point cancellation for counts up
# to a few billion, while still rejecting exactly antipodal balances.
MEAN_FLOOR = 1e-12

# Rayleigh test threshold used by the deterministic uniformity label.
RAYLEIGH_ALPHA = 0.01

# Integer mode weights within this relative margin are reported as a near
# tie when there is one exact highest bucket.
NEAR_TIE_RELATIVE_MARGIN = 0.05
MAX_REPORTED_CANDIDATES = 16
ANGLE_OUTPUT_DIGITS = 12
STAT_OUTPUT_DIGITS = 12


class DirectionAuditError(ValueError):
    """Raised when an audit option or input value cannot be interpreted."""


def _coerce_angle_value(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("empty angle string")
        return float(text)
    raise TypeError(f"unsupported angle value type: {type(value).__name__}")


def normalize_angle(angle: Any, unit: str = "degree") -> float:
    """Normalize an angle to ``[0, 360)`` degrees.

    Finite numeric values and numeric strings are accepted.  Non-finite
    values raise ``ValueError`` so callers can count them as invalid rather
    than accidentally mapping NaN or infinity to zero.
    """
    value = _coerce_angle_value(angle)
    if not math.isfinite(value):
        raise ValueError("angle must be finite")

    if unit == "degree":
        degrees = value
    elif unit == "radian":
        degrees = math.degrees(value)
    else:
        raise DirectionAuditError(f"unknown angle unit: {unit!r}")

    normalized = degrees % DEGREES_PER_CIRCLE
    # Defensive endpoint normalization.  Python's modulo already returns a
    # nonnegative result for a positive divisor, but this also removes -0.0
    # and any rounded 360.0 representation produced by a caller's arithmetic.
    if normalized == 0.0 or normalized == DEGREES_PER_CIRCLE:
        normalized = 0.0
    return normalized


def _clean_angle(angle: float | None) -> float | None:
    if angle is None:
        return None
    rounded = round(normalize_angle(angle), ANGLE_OUTPUT_DIGITS)
    if rounded == DEGREES_PER_CIRCLE:
        rounded = 0.0
    if rounded == 0.0:
        rounded = 0.0
    return rounded


def _clean_statistic(value: float | None) -> float | None:
    if value is None:
        return None
    rounded = round(value, STAT_OUTPUT_DIGITS)
    if rounded == 0.0:
        rounded = 0.0
    return rounded


class DirectionAuditor:
    """Incremental exact direction-bucket tracker.

    The retained state is a mapping from normalized direction to count.  Its
    size is the number of distinct real direction buckets, not the number of
    observations or a fixed resolution.
    """

    __slots__ = (
        "unit",
        "buckets",
        "valid_angle_count",
        "invalid_angle_count",
        "observed_angle_count",
    )

    def __init__(self, unit: str = "degree") -> None:
        if unit not in ("degree", "radian"):
            raise DirectionAuditError(f"unknown angle unit: {unit!r}")
        self.unit = unit
        self.buckets: dict[float, int] = {}
        self.valid_angle_count = 0
        self.invalid_angle_count = 0
        self.observed_angle_count = 0

    def add(self, angle: Any) -> bool:
        """Add one observation. Returns ``True`` when it was valid."""
        self.observed_angle_count += 1
        try:
            direction = normalize_angle(angle, self.unit)
        except (TypeError, ValueError, OverflowError):
            self.invalid_angle_count += 1
            return False

        self.buckets[direction] = self.buckets.get(direction, 0) + 1
        self.valid_angle_count += 1
        return True

    def add_many(self, angles: Iterable[Any]) -> None:
        for angle in angles:
            self.add(angle)

    def merge(self, other: "DirectionAuditor") -> "DirectionAuditor":
        """Merge another tracker's exact bucket counts into this tracker."""
        if not isinstance(other, DirectionAuditor):
            raise TypeError("can only merge DirectionAuditor instances")

        for direction, count in other.buckets.items():
            self.buckets[direction] = self.buckets.get(direction, 0) + count
        self.valid_angle_count += other.valid_angle_count
        self.invalid_angle_count += other.invalid_angle_count
        self.observed_angle_count += other.observed_angle_count
        return self

    @property
    def bucket_count(self) -> int:
        return len(self.buckets)

    def audit(self) -> dict[str, Any]:
        return audit_buckets(
            self.buckets,
            valid_angle_count=self.valid_angle_count,
            invalid_angle_count=self.invalid_angle_count,
            observed_angle_count=self.observed_angle_count,
            unit=self.unit,
        )


def merge_auditors(auditors: Iterable[DirectionAuditor]) -> DirectionAuditor:
    """Merge shard auditors in any order."""
    merged = DirectionAuditor()
    for auditor in auditors:
        merged.merge(auditor)
    return merged


def _empty_report(
    *,
    status: str,
    unit: str,
    observed_count: int,
    invalid_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "unit": unit,
        "observed_angle_count": observed_count,
        "valid_angle_count": 0,
        "invalid_angle_count": invalid_count,
        "bucket_count": 0,
        "concentration": None,
        "resultant_length": None,
        "circular_variance": None,
        "mean_direction_degrees": None,
        "primary_direction_degrees": None,
        "primary_directions": [],
        "primary_candidate_count": 0,
        "primary_tie_state": "empty",
        "primary_state": "empty",
        "mode_tie_state": "empty",
        "mode_candidates_degrees": [],
        "rayleigh": {
            "z": None,
            "p_value_approx": None,
            "alpha": RAYLEIGH_ALPHA,
        },
        "uniformity": {
            "label": "unknown",
            "is_uniform": None,
            "criterion": "no_valid_angles",
        },
        "cross_zero_boundary": {
            "state": "empty",
            "crosses_zero": False,
            "touches_zero_boundary": False,
            "boundary_degrees": 0.0,
            "wrap_gap_degrees": None,
            "largest_gap_degrees": None,
            "wrap_gap_is_largest": False,
            "selected_arc_wraps_zero": False,
            "lowest_direction_degrees": None,
            "highest_direction_degrees": None,
            "sector_start_degrees": None,
            "sector_end_degrees": None,
            "sector_span_degrees": None,
            "zero_direction_weight": 0,
            "tail_distance_to_zero_degrees": None,
            "distance_to_zero_boundary_degrees": None,
        },
    }


def audit_buckets(
    buckets: Mapping[float, int],
    *,
    valid_angle_count: int | None = None,
    invalid_angle_count: int = 0,
    observed_angle_count: int | None = None,
    unit: str = "degree",
) -> dict[str, Any]:
    """Compute the audit report from an exact normalized bucket map."""
    bucket_count = len(buckets)
    valid_count = len(buckets) and sum(buckets.values())
    if valid_angle_count is not None:
        # The supplied count is authoritative for merged state.  The bucket
        # sum is still useful as an internal consistency check in tests.
        valid_count = valid_angle_count
    if observed_angle_count is None:
        observed_count = valid_count + invalid_angle_count
    else:
        observed_count = observed_angle_count

    if valid_count <= 0 or bucket_count == 0:
        status = "empty" if invalid_angle_count == 0 else "invalid_input"
        return _empty_report(
            status=status,
            unit=unit,
            observed_count=observed_count,
            invalid_count=invalid_angle_count,
        )

    directions = sorted(buckets)

    sine_sum = 0.0
    cosine_sum = 0.0
    max_weight = 0
    second_max_weight = 0
    top_candidate_count = 0
    top_candidates: list[float] = []

    for direction in directions:
        weight = buckets[direction]
        if direction == 0.0:
            sine_value, cosine_value = 0.0, 1.0
        elif direction == 90.0:
            sine_value, cosine_value = 1.0, 0.0
        elif direction == 180.0:
            sine_value, cosine_value = 0.0, -1.0
        elif direction == 270.0:
            sine_value, cosine_value = -1.0, 0.0
        else:
            radians = direction * RADIANS_PER_DEGREE
            sine_value = math.sin(radians)
            cosine_value = math.cos(radians)
        sine_sum += weight * sine_value
        cosine_sum += weight * cosine_value

        if weight > max_weight:
            second_max_weight = max_weight
            max_weight = weight
            top_candidate_count = 1
            top_candidates = [direction]
        elif weight == max_weight:
            top_candidate_count += 1
            if len(top_candidates) < MAX_REPORTED_CANDIDATES:
                top_candidates.append(direction)
        elif weight > second_max_weight:
            second_max_weight = weight

    # One linear scan over adjacent sorted buckets, plus the explicit wrap
    # pair from the highest direction to the lowest direction + 360.  The
    # wrap gap is the gap that crosses the fixed zero boundary.
    largest_gap = -1.0
    largest_gap_index = 0
    largest_gap_is_wrap = False

    for index in range(bucket_count - 1):
        gap = directions[index + 1] - directions[index]
        if gap > largest_gap:
            largest_gap = gap
            largest_gap_index = index

    wrap_gap = directions[0] + DEGREES_PER_CIRCLE - directions[-1]
    if wrap_gap > largest_gap:
        largest_gap = wrap_gap
        largest_gap_index = bucket_count - 1
        largest_gap_is_wrap = True

    sector_start_index = (largest_gap_index + 1) % bucket_count
    sector_end_index = largest_gap_index
    sector_start = directions[sector_start_index]
    sector_end = directions[sector_end_index]
    sector_span = DEGREES_PER_CIRCLE - largest_gap
    unwrapped_sector_end = sector_start + sector_span

    wrap_gap_is_tied = abs(wrap_gap - largest_gap) <= 1e-9
    wrap_gap_is_largest = largest_gap_is_wrap or wrap_gap_is_tied
    selected_arc_wraps_zero = (
        unwrapped_sector_end > DEGREES_PER_CIRCLE + 1e-9
    )
    # The fixed zero boundary is crossed by a cluster when the wrap gap is
    # one of the small adjacent gaps inside that cluster.  A largest or tied
    # wrap gap is an empty separation at the coordinate cut instead.
    crosses_zero = bucket_count > 1 and not wrap_gap_is_largest
    touches_zero = (
        buckets.get(0.0, 0) > 0
        or min(directions[0], 0.0 if directions[-1] == 0.0 else DEGREES_PER_CIRCLE - directions[-1])
        <= 1e-9
    )
    zero_weight = buckets.get(0.0, 0)

    if crosses_zero:
        boundary_state = "crosses_zero"
    elif zero_weight > 0:
        boundary_state = "contains_zero_direction"
    elif largest_gap_is_wrap:
        boundary_state = "largest_gap_crosses_zero"
    else:
        boundary_state = "inside_linear_range"

    resultant_squared = cosine_sum * cosine_sum + sine_sum * sine_sum
    resultant_length = math.sqrt(max(0.0, resultant_squared)) / valid_count
    circular_variance = 1.0 - resultant_length
    rayleigh_z = resultant_squared / valid_count
    rayleigh_p_approx = math.exp(-rayleigh_z)

    if resultant_length >= MEAN_FLOOR:
        mean_direction = _clean_angle(
            math.degrees(math.atan2(sine_sum, cosine_sum))
        )
    else:
        mean_direction = None

    if bucket_count == 1 or resultant_length >= 0.8:
        uniformity_label = "concentrated"
        is_uniform = False
        uniformity_reason = "single_bucket_or_high_resultant_length"
    elif rayleigh_p_approx < RAYLEIGH_ALPHA:
        uniformity_label = "concentrated"
        is_uniform = False
        uniformity_reason = "rayleigh_test_below_alpha"
    else:
        uniformity_label = "uniform"
        is_uniform = True
        uniformity_reason = "rayleigh_test_at_or_above_alpha"

    near_tie_margin = max(1, math.ceil(NEAR_TIE_RELATIVE_MARGIN * max_weight))
    if top_candidate_count > 1:
        mode_tie_state = "exact"
    elif (
        second_max_weight > 0
        and max_weight - second_max_weight <= near_tie_margin
    ):
        mode_tie_state = "near"
    else:
        mode_tie_state = "none"

    mode_candidates = [_clean_angle(direction) for direction in top_candidates]

    if mean_direction is not None:
        primary_direction = mean_direction
        primary_directions = [mean_direction]
        if mode_tie_state == "near":
            primary_tie_state = "near"
            primary_state = "near_tie_primary"
        elif mode_tie_state == "exact":
            primary_tie_state = "merged_exact_buckets"
            primary_state = "circular_sector_merged"
        elif uniformity_label == "uniform":
            primary_tie_state = "none"
            primary_state = "uniform_central_direction"
        else:
            primary_tie_state = "none"
            primary_state = "unique"
    else:
        primary_direction = None
        primary_directions = mode_candidates
        primary_tie_state = mode_tie_state
        if mode_tie_state == "exact":
            primary_state = "exact_tie_without_resultant_direction"
        elif uniformity_label == "uniform":
            primary_state = "uniform_without_primary"
        else:
            primary_state = "undefined_resultant"

    status = "ok" if invalid_angle_count == 0 else "ok_with_invalid_angles"
    tail_distance = 0.0 if directions[-1] == 0.0 else DEGREES_PER_CIRCLE - directions[-1]

    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "unit": unit,
        "observed_angle_count": observed_count,
        "valid_angle_count": valid_count,
        "invalid_angle_count": invalid_angle_count,
        "bucket_count": bucket_count,
        "concentration": _clean_statistic(resultant_length),
        "resultant_length": _clean_statistic(resultant_length),
        "circular_variance": _clean_statistic(circular_variance),
        "mean_direction_degrees": mean_direction,
        "primary_direction_degrees": primary_direction,
        "primary_directions": primary_directions,
        "primary_candidate_count": top_candidate_count,
        "primary_tie_state": primary_tie_state,
        "primary_state": primary_state,
        "mode_tie_state": mode_tie_state,
        "mode_candidates_degrees": mode_candidates,
        "rayleigh": {
            "z": _clean_statistic(rayleigh_z),
            "p_value_approx": _clean_statistic(rayleigh_p_approx),
            "alpha": RAYLEIGH_ALPHA,
        },
        "uniformity": {
            "label": uniformity_label,
            "is_uniform": is_uniform,
            "criterion": uniformity_reason,
            "alpha": RAYLEIGH_ALPHA,
        },
        "cross_zero_boundary": {
            "state": boundary_state,
            "crosses_zero": crosses_zero,
            "touches_zero_boundary": touches_zero,
            "boundary_degrees": 0.0,
            "wrap_gap_degrees": _clean_statistic(wrap_gap),
            "largest_gap_degrees": _clean_statistic(largest_gap),
            "wrap_gap_is_largest": wrap_gap_is_largest,
            "selected_arc_wraps_zero": selected_arc_wraps_zero,
            "lowest_direction_degrees": _clean_angle(directions[0]),
            "highest_direction_degrees": _clean_angle(directions[-1]),
            "sector_start_degrees": _clean_angle(sector_start),
            "sector_end_degrees": _clean_angle(sector_end),
            "sector_span_degrees": _clean_statistic(sector_span),
            "zero_direction_weight": zero_weight,
            "tail_distance_to_zero_degrees": _clean_statistic(tail_distance),
            "distance_to_zero_boundary_degrees": _clean_statistic(
                min(
                    directions[0],
                    0.0
                    if directions[-1] == 0.0
                    else DEGREES_PER_CIRCLE - directions[-1],
                )
            ),
        },
    }


def audit_directions(
    angles: Iterable[Any],
    unit: str = "degree",
) -> dict[str, Any]:
    """Audit an iterable of angles in one streaming pass.

    The returned dictionary is JSON-serializable.  Invalid observations are
    counted in ``invalid_angle_count`` and never normalized to zero.
    """
    auditor = DirectionAuditor(unit=unit)
    auditor.add_many(angles)
    return auditor.audit()
