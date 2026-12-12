"""Lag kernels.

Every lag has its own Welford accumulator and its own pair count.  The kernel
never reuses a global denominator or a full cross-product matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .prepare import PreparedPair


STATE_OK = "ok"
STATE_NO_PAIRS = "no_overlap"
STATE_SINGLE_PAIR = "single_overlap"
STATE_CONSTANT_LEFT = "constant_left"
STATE_CONSTANT_RIGHT = "constant_right"
STATE_NONFINITE = "nonfinite"


NATIVE_STATE_NAMES = {
    0: STATE_OK,
    1: STATE_NO_PAIRS,
    2: STATE_SINGLE_PAIR,
    3: STATE_CONSTANT_LEFT,
    4: STATE_CONSTANT_RIGHT,
    5: STATE_NONFINITE,
}


@dataclass
class RawLagResult:
    lag: int
    coefficient: float | None
    overlap_count: int
    matched_time_point_count: int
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
        return dict(self.__dict__)


def _empty_result(lag: int) -> RawLagResult:
    return RawLagResult(
        lag=lag,
        coefficient=None,
        overlap_count=0,
        matched_time_point_count=0,
        state=STATE_NO_PAIRS,
        x_index_min=None,
        x_index_max=None,
        y_index_min=None,
        y_index_max=None,
        x_time_min=None,
        x_time_max=None,
        y_time_min=None,
        y_time_max=None,
    )


def _finalize_welford(
    *,
    pairs: int,
    mean_x: float,
    mean_y: float,
    squared_x: float,
    squared_y: float,
    cross: float,
) -> tuple[float | None, str]:
    if pairs == 0:
        return None, STATE_NO_PAIRS
    if pairs == 1:
        return None, STATE_SINGLE_PAIR
    if not all(math.isfinite(value) for value in (mean_x, mean_y, squared_x, squared_y, cross)):
        return None, STATE_NONFINITE
    if squared_x <= 0.0:
        return None, STATE_CONSTANT_LEFT
    if squared_y <= 0.0:
        return None, STATE_CONSTANT_RIGHT
    denominator = math.sqrt(max(0.0, squared_x * squared_y))
    if denominator <= 0.0 or not math.isfinite(cross / denominator):
        return None, STATE_NONFINITE
    coefficient = cross / denominator
    if pairs == 2:
        # Two non-constant points have an exact Pearson correlation of +1 or -1.
        return (1.0 if coefficient >= 0.0 else -1.0), STATE_OK
    return max(-1.0, min(1.0, coefficient)), STATE_OK


def run_python_kernel(
    pair: PreparedPair,
    lag_min: int,
    lag_max: int,
    duplicate_policy: str = "ordered_occurrence",
) -> list[RawLagResult]:
    if duplicate_policy not in {"ordered_occurrence", "cartesian"}:
        raise ValueError(f"unsupported duplicate policy {duplicate_policy!r}")

    left = pair.left
    right = pair.right
    y_groups: dict[int, list[int]] = {}
    for index, time_key in enumerate(right.time_keys):
        y_groups.setdefault(time_key, []).append(index)

    results: list[RawLagResult] = []
    for lag in range(lag_min, lag_max + 1):
        count = 0
        mean_x = 0.0
        mean_y = 0.0
        squared_x = 0.0
        squared_y = 0.0
        cross = 0.0
        matched_keys: set[int] = set()
        x_index_min: int | None = None
        x_index_max: int | None = None
        y_index_min: int | None = None
        y_index_max: int | None = None
        x_time_min: int | None = None
        x_time_max: int | None = None
        y_time_min: int | None = None
        y_time_max: int | None = None

        for i, x_time_key in enumerate(left.time_keys):
            candidate_y_indices = y_groups.get(x_time_key + lag)
            if candidate_y_indices is None:
                continue

            if duplicate_policy == "ordered_occurrence":
                rank = left.ranks[i]
                if rank >= len(candidate_y_indices):
                    continue
                pair_indices = (candidate_y_indices[rank],)
            else:
                pair_indices = candidate_y_indices

            x_value = left.values[i]
            x_valid = left.valid[i]

            for j in pair_indices:
                if not x_valid or not right.valid[j]:
                    continue
                y_value = right.values[j]

                count += 1
                delta_x = x_value - mean_x
                mean_x += delta_x / count
                delta_x_new = x_value - mean_x
                squared_x += delta_x * delta_x_new

                delta_y = y_value - mean_y
                mean_y += delta_y / count
                delta_y_new = y_value - mean_y
                squared_y += delta_y * delta_y_new

                cross += delta_x * delta_y_new
                matched_keys.add(x_time_key)

                if x_index_min is None or i < x_index_min:
                    x_index_min = i
                if x_index_max is None or i > x_index_max:
                    x_index_max = i
                if y_index_min is None or j < y_index_min:
                    y_index_min = j
                if y_index_max is None or j > y_index_max:
                    y_index_max = j
                x_key = left.time_keys[i]
                y_key = right.time_keys[j]
                if x_time_min is None or x_key < x_time_min:
                    x_time_min = x_key
                if x_time_max is None or x_key > x_time_max:
                    x_time_max = x_key
                if y_time_min is None or y_key < y_time_min:
                    y_time_min = y_key
                if y_time_max is None or y_key > y_time_max:
                    y_time_max = y_key

        coefficient, state = _finalize_welford(
            pairs=count,
            mean_x=mean_x,
            mean_y=mean_y,
            squared_x=squared_x,
            squared_y=squared_y,
            cross=cross,
        )
        results.append(
            RawLagResult(
                lag=lag,
                coefficient=coefficient,
                overlap_count=count,
                matched_time_point_count=len(matched_keys),
                state=state,
                x_index_min=x_index_min,
                x_index_max=x_index_max,
                y_index_min=y_index_min,
                y_index_max=y_index_max,
                x_time_min=x_time_min,
                x_time_max=x_time_max,
                y_time_min=y_time_min,
                y_time_max=y_time_max,
            )
        )
    return results


def run_kernel(
    pair: PreparedPair,
    lag_min: int,
    lag_max: int,
    duplicate_policy: str = "ordered_occurrence",
    backend: str = "auto",
) -> tuple[list[RawLagResult], str]:
    if backend == "python":
        return run_python_kernel(pair, lag_min, lag_max, duplicate_policy), "python-welford"

    if backend in {"auto", "native"}:
        from .native import run_native_kernel

        try:
            results = run_native_kernel(
                pair,
                lag_min=lag_min,
                lag_max=lag_max,
                duplicate_policy=duplicate_policy,
            )
            return results, "cpp17-long-double-welford"
        except Exception as exc:  # noqa: BLE001 - fallback is part of the contract
            if backend == "native":
                raise
            fallback = run_python_kernel(pair, lag_min, lag_max, duplicate_policy)
            return fallback, f"python-welford-after-native-error:{type(exc).__name__}"

    raise ValueError(f"unsupported backend {backend!r}")
