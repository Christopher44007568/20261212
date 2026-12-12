"""Independent high-precision reference using exact rational accumulators."""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from .prepare import PreparedPair, extract_stream, prepare_pair
from .selection import SelectionCandidate, choose_best_lag

getcontext().prec = 80


@dataclass(frozen=True)
class ReferenceLag:
    lag: int
    overlap_count: int
    matched_time_point_count: int
    coefficient: Decimal | None
    coefficient_float: float | None
    state: str
    x_index_min: int | None
    x_index_max: int | None
    y_index_min: int | None
    y_index_max: int | None
    x_time_min: int | None
    x_time_max: int | None
    y_time_min: int | None
    y_time_max: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lag": self.lag,
            "overlap_count": self.overlap_count,
            "matched_time_point_count": self.matched_time_point_count,
            "coefficient": str(self.coefficient) if self.coefficient is not None else None,
            "coefficient_float": self.coefficient_float,
            "state": self.state,
            "sample_range": {
                "left_index": [self.x_index_min, self.x_index_max],
                "right_index": [self.y_index_min, self.y_index_max],
                "left_time_tick": [self.x_time_min, self.x_time_max],
                "right_time_tick": [self.y_time_min, self.y_time_max],
            },
        }


def _decimal_from_fraction(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)


def reference_scan_prepared(
    pair: PreparedPair,
    lag_min: int,
    lag_max: int,
    duplicate_policy: str = "ordered_occurrence",
) -> list[ReferenceLag]:
    left = pair.left
    right = pair.right
    y_groups: dict[int, list[int]] = {}
    for index, time_key in enumerate(right.time_keys):
        y_groups.setdefault(time_key, []).append(index)

    references: list[ReferenceLag] = []
    for lag in range(lag_min, lag_max + 1):
        count = 0
        sum_x = Fraction(0)
        sum_y = Fraction(0)
        sum_xx = Fraction(0)
        sum_yy = Fraction(0)
        sum_xy = Fraction(0)
        matched_keys: set[int] = set()
        ranges = {
            "x_index_min": None,
            "x_index_max": None,
            "y_index_min": None,
            "y_index_max": None,
            "x_time_min": None,
            "x_time_max": None,
            "y_time_min": None,
            "y_time_max": None,
        }

        for i, x_time_key in enumerate(left.time_keys):
            group = y_groups.get(x_time_key + lag)
            if group is None:
                continue
            if duplicate_policy == "ordered_occurrence":
                rank = left.ranks[i]
                if rank >= len(group):
                    continue
                pair_indices = (group[rank],)
            elif duplicate_policy == "cartesian":
                pair_indices = group
            else:
                raise ValueError(f"unsupported duplicate policy {duplicate_policy!r}")

            for j in pair_indices:
                if not left.valid[i] or not right.valid[j]:
                    continue
                x = left.fractions[i]
                y = right.fractions[j]
                count += 1
                sum_x += x
                sum_y += y
                sum_xx += x * x
                sum_yy += y * y
                sum_xy += x * y
                matched_keys.add(x_time_key)

                i_key = i
                j_key = j
                x_key = left.time_keys[i]
                y_key = right.time_keys[j]
                ranges["x_index_min"] = i_key if ranges["x_index_min"] is None else min(ranges["x_index_min"], i_key)
                ranges["x_index_max"] = i_key if ranges["x_index_max"] is None else max(ranges["x_index_max"], i_key)
                ranges["y_index_min"] = j_key if ranges["y_index_min"] is None else min(ranges["y_index_min"], j_key)
                ranges["y_index_max"] = j_key if ranges["y_index_max"] is None else max(ranges["y_index_max"], j_key)
                ranges["x_time_min"] = x_key if ranges["x_time_min"] is None else min(ranges["x_time_min"], x_key)
                ranges["x_time_max"] = x_key if ranges["x_time_max"] is None else max(ranges["x_time_max"], x_key)
                ranges["y_time_min"] = y_key if ranges["y_time_min"] is None else min(ranges["y_time_min"], y_key)
                ranges["y_time_max"] = y_key if ranges["y_time_max"] is None else max(ranges["y_time_max"], y_key)

        coefficient_decimal: Decimal | None = None
        coefficient_float: float | None = None
        if count == 0:
            state = "no_overlap"
        elif count == 1:
            state = "single_overlap"
        else:
            n = Fraction(count)
            var_x = sum_xx - sum_x * sum_x / n
            var_y = sum_yy - sum_y * sum_y / n
            covariance = sum_xy - sum_x * sum_y / n
            if var_x <= 0:
                state = "constant_left"
            elif var_y <= 0:
                state = "constant_right"
            else:
                centered_product = _decimal_from_fraction(var_x * var_y)
                denominator = centered_product.sqrt()
                coefficient_decimal = _decimal_from_fraction(covariance) / denominator
                if coefficient_decimal > 1:
                    coefficient_decimal = Decimal(1)
                elif coefficient_decimal < -1:
                    coefficient_decimal = Decimal(-1)
                coefficient_float = float(coefficient_decimal)
                state = "ok"

        references.append(
            ReferenceLag(
                lag=lag,
                overlap_count=count,
                matched_time_point_count=len(matched_keys),
                coefficient=coefficient_decimal,
                coefficient_float=coefficient_float,
                state=state,
                **ranges,
            )
        )
    return references


def reference_lag_scan(
    left: Any,
    right: Any,
    *,
    lag_min: int,
    lag_max: int,
    alignment: str = "auto",
    time_unit: str = "s",
    tick_seconds: object | None = None,
    duplicate_policy: str = "ordered_occurrence",
) -> list[ReferenceLag]:
    left_stream = extract_stream(left, "left")
    right_stream = extract_stream(right, "right")
    pair = prepare_pair(
        left_stream,
        right_stream,
        alignment=alignment,
        time_unit=time_unit,
        tick_seconds=tick_seconds,
        keep_exact=True,
    )
    return reference_scan_prepared(
        pair,
        lag_min=lag_min,
        lag_max=lag_max,
        duplicate_policy=duplicate_policy,
    )


def select_reference_best(references: Sequence[ReferenceLag]) -> ReferenceLag | None:
    evaluable = [item for item in references if item.state == "ok" and item.coefficient is not None]
    if not evaluable:
        return None
    candidates = [
        SelectionCandidate(
            lag=item.lag,
            strength=abs(float(item.coefficient)),
            overlap_count=item.overlap_count,
        )
        for item in evaluable
    ]
    decision = choose_best_lag(candidates)
    if decision is None:
        return None
    return next(item for item in evaluable if item.lag == decision.lag)
