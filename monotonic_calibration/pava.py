"""Weighted PAVA core and result contracts.

The hot state uses parallel arrays rather than one Python object per live
block.  Violation transitions are stored as compact tuples and converted to
the public :class:`Violation` records when a fit result is materialized.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence


DEFAULT_SOURCE_ID = "weight-input"


class MonotonicError(ValueError):
    """Raised when an input or checkpoint violates the regression contract."""


def coerce_floats(values: Sequence[Any], name: str) -> list[float]:
    """Convert a numeric sequence to finite binary64 floats."""
    try:
        count = len(values)
    except TypeError as exc:
        raise MonotonicError(f"{name} must be a sequence") from exc

    result: list[float] = []
    append = result.append
    for index, value in enumerate(values):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MonotonicError(f"{name}[{index}] is not numeric: {value!r}") from exc
        if not math.isfinite(number):
            raise MonotonicError(f"{name}[{index}] must be finite, got {number}")
        append(number)

    if len(result) != count:
        raise MonotonicError(f"{name} changed length while being converted")
    return result


def check_equal_lengths(n: int, *arrays: Sequence[Any] | None) -> None:
    for array in arrays:
        if array is not None and len(array) != n:
            raise MonotonicError(
                "features, targets, weights and sources must have equal length"
            )


def source_label(source_id: Any) -> str | int:
    if source_id is None:
        return "default"
    try:
        hash(source_id)
    except TypeError as exc:
        raise MonotonicError("weight source ids must be hashable") from exc
    return source_id


@dataclass(frozen=True)
class WeightSource:
    """Aggregated weight contribution from one provenance label."""

    source_id: str | int
    weight_sum: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "weight_sum": self.weight_sum,
            "sample_count": self.sample_count,
        }


class Violation(NamedTuple):
    """One adjacent-block fold resolved by PAVA."""

    violation_id: str
    position: int
    boundary_index: int
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    left_value: float
    right_value: float
    detected_at_index: int
    merge_order: int
    kind: str = "weighted_mean_fold"

    def to_dict(self) -> dict[str, Any]:
        return dict(zip(self._fields, self))


@dataclass(frozen=True)
class Segment:
    """One final constant fitted plateau."""

    ordinal: int
    segment_id: str
    stable_id: str
    start_index: int
    end_index: int
    feature_start: float
    feature_end: float
    value: float
    weight_sum: float
    weighted_target_sum: float
    member_count: int
    weight_sources: tuple[WeightSource, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["weight_sources"] = [source.to_dict() for source in self.weight_sources]
        return data


@dataclass
class MonotonicFit:
    """Complete result of a batch or recovered streaming fit."""

    n_samples: int
    fitted_values: list[float]
    segments: list[Segment]
    predictions: list[float]
    violations: list[Violation]
    monotonicity: dict[str, Any]
    interruption: dict[str, Any]
    stats: dict[str, Any]

    def predict(
        self,
        queries: Sequence[float] | float,
        *,
        boundary: str = "left",
        out_of_bounds: str = "clip",
    ) -> list[float] | float:
        return predict_segments(
            self.segments,
            queries,
            boundary=boundary,
            out_of_bounds=out_of_bounds,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "monotonic-calibration/v1",
            "n_samples": self.n_samples,
            "fitted_values": self.fitted_values,
            "predictions": self.predictions,
            "segments": [segment.to_dict() for segment in self.segments],
            "violations": [violation.to_dict() for violation in self.violations],
            "monotonicity": self.monotonicity,
            "interruption": self.interruption,
            "stats": self.stats,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


def _add_provenance(
    prov: dict[str | int, list[float | int]],
    source_id: str | int,
    weight_sum: float,
    count: int,
) -> None:
    entry = prov.get(source_id)
    if entry is None:
        prov[source_id] = [weight_sum, count]
    else:
        entry[0] = float(entry[0]) + weight_sum
        entry[1] = int(entry[1]) + count


def _merge_provenance(
    source_labels: list[str | int | None],
    provenance: list[dict[str | int, list[float | int]] | None],
    destination: int,
    source: int,
    weight_sums: list[float],
    counts: list[int],
) -> None:
    """Merge source attribution from stack index ``source`` into ``destination``."""
    destination_prov = provenance[destination]
    source_prov = provenance[source]

    if destination_prov is not None:
        if source_prov is not None:
            for source_id, entry in source_prov.items():
                _add_provenance(
                    destination_prov, source_id, float(entry[0]), int(entry[1])
                )
        else:
            _add_provenance(
                destination_prov,
                source_labels[source] if source_labels[source] is not None else DEFAULT_SOURCE_ID,
                weight_sums[source],
                counts[source],
            )
        return

    if source_prov is not None:
        destination_source = source_labels[destination]
        provenance[destination] = source_prov
        source_labels[destination] = None
        _add_provenance(
            source_prov,
            destination_source if destination_source is not None else DEFAULT_SOURCE_ID,
            weight_sums[destination],
            counts[destination],
        )
        return

    destination_source = source_labels[destination]
    if destination_source == source_labels[source]:
        return

    merged_prov = {
        destination_source if destination_source is not None else DEFAULT_SOURCE_ID: [
            weight_sums[destination],
            counts[destination],
        ]
    }
    provenance[destination] = merged_prov
    source_labels[destination] = None
    _add_provenance(
        merged_prov,
        source_labels[source] if source_labels[source] is not None else DEFAULT_SOURCE_ID,
        weight_sums[source],
        counts[source],
    )


class PavaEngine:
    """Incremental weighted PAVA state with compact parallel block arrays."""

    def __init__(
        self,
        *,
        merge_equal: bool = True,
        default_source: str | int = DEFAULT_SOURCE_ID,
    ) -> None:
        self.merge_equal = merge_equal
        self.default_source = source_label(default_source)

        self.block_start: list[int] = []
        self.block_end: list[int] = []
        self.block_count: list[int] = []
        self.block_x_left: list[float] = []
        self.block_x_right: list[float] = []
        self.block_weight_sum: list[float] = []
        self.block_weighted_sum: list[float] = []
        self.block_value: list[float] = []
        self.block_source: list[str | int | None] = []
        self.block_provenance: list[dict[str | int, list[float | int]] | None] = []

        # Tuple fields:
        # position, left_start, left_end, right_start, right_end,
        # left_value, right_value, detected_at_index, merge_order.
        self.violation_records: list[tuple[Any, ...]] = []
        self.processed = 0
        self.positive_samples = 0
        self.zero_weight_samples = 0
        self.merges = 0
        self.equal_merges = 0
        self.batches = 0

    @property
    def block_count_live(self) -> int:
        return len(self.block_start)

    def add_batch(
        self,
        features: Sequence[float],
        targets: Sequence[float],
        weights: Sequence[float] | None = None,
        *,
        source_id: str | int = DEFAULT_SOURCE_ID,
        source_ids: Sequence[str | int] | None = None,
    ) -> int:
        xs = coerce_floats(features, "features")
        ys = coerce_floats(targets, "targets")
        ws = None if weights is None else coerce_floats(weights, "weights")
        if source_ids is not None:
            check_equal_lengths(len(xs), ys, ws, source_ids)
        else:
            check_equal_lengths(len(xs), ys, ws)
        return self.add_coerced(
            xs, ys, ws, source_id=source_id, source_ids=source_ids
        )

    def add_coerced(
        self,
        xs: list[float],
        ys: list[float],
        ws: list[float] | None,
        *,
        source_id: str | int = DEFAULT_SOURCE_ID,
        source_ids: Sequence[str | int] | None = None,
    ) -> int:
        n = len(xs)
        if n == 0:
            return 0

        scalar_source = source_label(source_id)
        self.batches += 1

        bs = self.block_start
        be = self.block_end
        bc = self.block_count
        xl = self.block_x_left
        xr = self.block_x_right
        bw = self.block_weight_sum
        bsy = self.block_weighted_sum
        bv = self.block_value
        bsrc = self.block_source
        bprov = self.block_provenance
        records = self.violation_records

        for offset in range(n):
            index = self.processed
            self.processed += 1
            x = xs[offset]
            y = ys[offset]
            weight = 1.0 if ws is None else ws[offset]

            if weight < 0.0:
                raise MonotonicError(
                    f"weight at global index {index} is negative: {weight}"
                )
            if weight == 0.0:
                self.zero_weight_samples += 1
                continue

            self.positive_samples += 1
            source = (
                scalar_source
                if source_ids is None
                else source_label(source_ids[offset])
            )
            weighted_sum = weight * y
            value = weighted_sum / weight

            bs.append(index)
            be.append(index)
            bc.append(1)
            xl.append(x)
            xr.append(x)
            bw.append(weight)
            bsy.append(weighted_sum)
            bv.append(value)
            bsrc.append(source)
            bprov.append(None)

            while len(bv) >= 2:
                left = len(bv) - 2
                right = left + 1
                if self.merge_equal:
                    should_merge = bv[left] >= bv[right]
                else:
                    should_merge = bv[left] > bv[right]
                if not should_merge:
                    break

                left_value = bv[left]
                right_value = bv[right]
                if left_value > right_value:
                    records.append(
                        (
                            be[right],  # right.start equals block start
                            bs[left],
                            be[left],
                            bs[right],
                            be[right],
                            left_value,
                            right_value,
                            index,
                            self.merges + 1,
                        )
                    )
                else:
                    self.equal_merges += 1

                _merge_provenance(bsrc, bprov, left, right, bw, bc)

                be[left] = be[right]
                xr[left] = xr[right]
                bc[left] += bc[right]
                bw[left] += bw[right]
                bsy[left] += bsy[right]
                bv[left] = bsy[left] / bw[left]

                del bs[right]
                del be[right]
                del bc[right]
                del xl[right]
                del xr[right]
                del bw[right]
                del bsy[right]
                del bv[right]
                del bsrc[right]
                del bprov[right]
                self.merges += 1

        return n

    def violation_objects(self) -> list[Violation]:
        return [
            Violation(
                violation_id=f"V-{index + 1:06d}",
                position=record[0],
                boundary_index=record[0],
                left_start=record[1],
                left_end=record[2],
                right_start=record[3],
                right_end=record[4],
                left_value=record[5],
                right_value=record[6],
                detected_at_index=record[7],
                merge_order=record[8],
            )
            for index, record in enumerate(self.violation_records)
        ]

    def materialize_segments(
        self,
    ) -> tuple[list[Segment], list[float], dict[str, Any]]:
        n = self.processed
        fitted = [0.0] * n

        if n == 0:
            return [], fitted, {"zero_weight_only": False}

        if not self.block_start:
            value = 0.0
            segment = Segment(
                ordinal=0,
                segment_id="segment-0000",
                stable_id="M0000000000-M0000000000",
                start_index=0,
                end_index=n - 1,
                feature_start=0.0,
                feature_end=0.0,
                value=value,
                weight_sum=0.0,
                weighted_target_sum=0.0,
                member_count=n,
                weight_sources=(WeightSource(DEFAULT_SOURCE_ID, 0.0, n),),
            )
            fitted[:] = [value] * n
            return [segment], fitted, {"zero_weight_only": True}

        segments: list[Segment] = []
        block_count = len(self.block_start)
        for ordinal in range(block_count):
            block_start = self.block_start[ordinal]
            start_index = 0 if ordinal == 0 else block_start
            end_index = (
                self.block_start[ordinal + 1] - 1
                if ordinal + 1 < block_count
                else n - 1
            )
            value = self.block_value[ordinal]
            fitted[start_index : end_index + 1] = [value] * (
                end_index - start_index + 1
            )

            prov = self.block_provenance[ordinal]
            sources: list[WeightSource] = []
            if prov is not None:
                for source_id, entry in sorted(
                    prov.items(), key=lambda item: str(item[0])
                ):
                    sources.append(
                        WeightSource(source_id, float(entry[0]), int(entry[1]))
                    )
            else:
                source_id = self.block_source[ordinal]
                sources.append(
                    WeightSource(
                        source_id if source_id is not None else DEFAULT_SOURCE_ID,
                        self.block_weight_sum[ordinal],
                        self.block_count[ordinal],
                    )
                )

            stable_id = (
                f"M{self.block_start[ordinal]:012d}-M{self.block_end[ordinal]:012d}"
            )
            segments.append(
                Segment(
                    ordinal=ordinal,
                    segment_id=f"segment-{ordinal:04d}",
                    stable_id=stable_id,
                    start_index=start_index,
                    end_index=end_index,
                    feature_start=self.block_x_left[ordinal],
                    feature_end=self.block_x_right[ordinal],
                    value=value,
                    weight_sum=self.block_weight_sum[ordinal],
                    weighted_target_sum=self.block_weighted_sum[ordinal],
                    member_count=end_index - start_index + 1,
                    weight_sources=tuple(sources),
                )
            )

        decreases = 0.0
        for left, right in zip(segments, segments[1:]):
            decreases = max(decreases, left.value - right.value)
        monotonicity = {
            "is_monotonic": decreases <= 0.0,
            "max_decrease": max(0.0, decreases),
            "checked_boundaries": len(segments) - 1,
            "merge_equal_plateaus": self.merge_equal,
        }
        return segments, fitted, monotonicity

    def build_fit(
        self,
        *,
        queries: Sequence[float] | float | None = None,
        query_boundary: str = "left",
        out_of_bounds: str = "clip",
        interruption: dict[str, Any] | None = None,
        extra_stats: dict[str, Any] | None = None,
    ) -> MonotonicFit:
        segments, fitted, monotonicity = self.materialize_segments()
        if self.processed == 0:
            monotonicity = {
                "is_monotonic": True,
                "max_decrease": 0.0,
                "checked_boundaries": 0,
                "merge_equal_plateaus": self.merge_equal,
            }
        elif monotonicity.get("zero_weight_only"):
            monotonicity.update(
                {"is_monotonic": True, "max_decrease": 0.0, "checked_boundaries": 0}
            )

        if queries is None:
            predictions = list(fitted)
        else:
            predictions = predict_segments(
                segments,
                queries,
                boundary=query_boundary,
                out_of_bounds=out_of_bounds,
            )
            if isinstance(predictions, float):
                predictions = [predictions]

        stats = {
            "engine": "python-float64-pava-compact",
            "n_samples": self.processed,
            "n_positive_weight_samples": self.positive_samples,
            "n_zero_weight_samples": self.zero_weight_samples,
            "n_segments": len(segments),
            "n_violations": len(self.violation_records),
            "n_merges": self.merges,
            "n_equal_plateau_merges": self.equal_merges,
            "n_batches": self.batches,
            "state_blocks": len(self.block_start),
            "state_grows_with_knots": True,
        }
        if extra_stats:
            stats.update(extra_stats)

        return MonotonicFit(
            n_samples=self.processed,
            fitted_values=fitted,
            segments=segments,
            predictions=predictions,
            violations=self.violation_objects(),
            monotonicity=monotonicity,
            interruption=interruption
            or {"state": "complete", "recovery_count": 0, "checkpoint_ids": []},
            stats=stats,
        )


def predict_segments(
    segments: Sequence[Segment],
    queries: Sequence[float] | float,
    *,
    boundary: str = "left",
    out_of_bounds: str = "clip",
) -> list[float] | float:
    """Predict the step function represented by final PAVA segments."""
    if not segments:
        raise MonotonicError("cannot predict from an empty monotonic fit")
    if boundary not in {"left", "right"}:
        raise MonotonicError("boundary must be 'left' or 'right'")
    if out_of_bounds not in {"clip", "nan", "raise"}:
        raise MonotonicError("out_of_bounds must be 'clip', 'nan' or 'raise'")

    scalar = isinstance(queries, (int, float)) and not isinstance(queries, bool)
    raw_queries = (
        [float(queries)] if scalar else coerce_floats(queries, "queries")
    )
    thresholds = [
        segment.feature_start if boundary == "left" else segment.feature_end
        for segment in segments
    ]
    first_feature = segments[0].feature_start
    last_feature = segments[-1].feature_end
    result: list[float] = []

    for query in raw_queries:
        if out_of_bounds == "raise" and (
            query < first_feature or query > last_feature
        ):
            raise MonotonicError(f"query {query} is outside training feature range")
        if out_of_bounds == "nan" and (
            query < first_feature or query > last_feature
        ):
            result.append(math.nan)
            continue

        if boundary == "left":
            index = bisect_right(thresholds, query) - 1
        else:
            index = bisect_left(thresholds, query)
        index = min(max(index, 0), len(segments) - 1)
        result.append(segments[index].value)

    return result[0] if scalar else result


def fit_monotonic(
    features: Sequence[float],
    targets: Sequence[float],
    weights: Sequence[float] | None = None,
    *,
    weight_sources: Sequence[str | int] | None = None,
    queries: Sequence[float] | float | None = None,
    merge_equal: bool = True,
    sort_features: bool = True,
    query_boundary: str = "left",
    out_of_bounds: str = "clip",
) -> MonotonicFit:
    """Fit a weighted nondecreasing isotonic regression in one batch."""
    xs = coerce_floats(features, "features")
    ys = coerce_floats(targets, "targets")
    ws = None if weights is None else coerce_floats(weights, "weights")
    if weight_sources is not None:
        check_equal_lengths(len(xs), ys, ws, weight_sources)
    else:
        check_equal_lengths(len(xs), ys, ws)

    order: list[int] | None = None
    process_xs = xs
    process_ys = ys
    process_ws = ws
    process_sources = weight_sources

    already_sorted = all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    if sort_features and not already_sorted:
        order = sorted(range(len(xs)), key=lambda i: (xs[i], i))
        process_xs = [xs[i] for i in order]
        process_ys = [ys[i] for i in order]
        if ws is not None:
            process_ws = [ws[i] for i in order]
        if weight_sources is not None:
            process_sources = [weight_sources[i] for i in order]

    engine = PavaEngine(merge_equal=merge_equal)
    engine.add_coerced(
        process_xs, process_ys, process_ws, source_ids=process_sources
    )
    fit = engine.build_fit(
        queries=queries,
        query_boundary=query_boundary,
        out_of_bounds=out_of_bounds,
        interruption={
            "state": "complete",
            "recovery_count": 0,
            "checkpoint_ids": [],
        },
        extra_stats={
            "input_order": "sorted_stable" if order is not None else "provided"
        },
    )

    if order is not None:
        aligned = [0.0] * len(xs)
        for processed_index, original_index in enumerate(order):
            aligned[original_index] = fit.fitted_values[processed_index]
        fit.fitted_values = aligned

    return fit
