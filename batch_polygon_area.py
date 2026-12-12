"""Batch polygon area, winding and endpoint-identity computation.

Area values use the correctly rounded float64 sum of the same float64 edge
cross products in both paths.  Winding uses the exact rational sign of the
input coordinates.  The batch path only invokes that exact check when
catastrophic cancellation can make the rounded sum's sign unreliable.

A first/last point pair is reported as closed only when both coordinates are
bit-identical.  That repeated point never creates an extra edge.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "AreaResult",
    "polygon_area_batch",
    "polygon_area_reference",
    "BatchPolygonArea",
    "batch_polygon_area",
]


@dataclass
class AreaResult:
    """Outputs for one batch.

    Error positions use -1 for valid polygons.  An invalid polygon stores the
    offending local vertex index in :attr:`errors`; its area values are NaN,
    its winding is zero and its endpoint identity is false.
    """

    signed_areas: np.ndarray
    absolute_areas: np.ndarray
    windings: np.ndarray
    closed: np.ndarray
    errors: np.ndarray
    vertex_counts: np.ndarray


def _point_closed(first: Tuple[float, float], last: Tuple[float, float]) -> bool:
    return bool(first[0] == last[0] and first[1] == last[1])


def _reference_polygon(
    points: Sequence[Sequence[float]],
) -> Tuple[float, float, int, bool, int, int]:
    count = len(points)
    if count == 0:
        return math.nan, math.nan, 0, False, 0, 0

    coords: List[Tuple[float, float]] = []
    for local_index, point in enumerate(points):
        try:
            if len(point) != 2:
                return math.nan, math.nan, 0, False, local_index, count
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError, OverflowError):
            return math.nan, math.nan, 0, False, local_index, count
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.nan, math.nan, 0, False, local_index, count
        coords.append((x, y))

    is_closed = count > 1 and _point_closed(coords[0], coords[-1])
    edge_count = count - 1 if is_closed else count
    exact_sum = Fraction(0)
    rounded_terms: List[float] = []

    for i in range(edge_count):
        x_i, y_i = coords[i]
        x_j, y_j = coords[(i + 1) % count]
        with np.errstate(over="ignore", invalid="ignore"):
            rounded_cross = x_i * y_j - y_i * x_j
        if not math.isfinite(rounded_cross):
            return math.nan, math.nan, 0, is_closed, i, count
        rounded_terms.append(rounded_cross)
        exact_sum += Fraction(x_i) * Fraction(y_j) - Fraction(y_i) * Fraction(x_j)

    signed_twice = math.fsum(rounded_terms)
    if exact_sum > 0:
        winding = 1
    elif exact_sum < 0:
        winding = -1
    else:
        winding = 0

    signed_area = signed_twice / 2.0
    return signed_area, abs(signed_area), winding, is_closed, -1, count


def polygon_area_reference(
    polygons: Sequence[Sequence[Sequence[float]]],
) -> AreaResult:
    """Per-vertex high-precision reference and throughput baseline."""
    polygon_count = len(polygons)
    signed_areas = np.full(polygon_count, math.nan, dtype=np.float64)
    absolute_areas = np.full(polygon_count, math.nan, dtype=np.float64)
    windings = np.zeros(polygon_count, dtype=np.int8)
    closed = np.zeros(polygon_count, dtype=np.bool_)
    errors = np.full(polygon_count, -1, dtype=np.int64)
    vertex_counts = np.zeros(polygon_count, dtype=np.int64)

    for polygon_index, polygon in enumerate(polygons):
        signed, absolute, winding, is_closed, error, count = _reference_polygon(polygon)
        signed_areas[polygon_index] = signed
        absolute_areas[polygon_index] = absolute
        windings[polygon_index] = winding
        closed[polygon_index] = is_closed
        errors[polygon_index] = error
        vertex_counts[polygon_index] = count

    return AreaResult(signed_areas, absolute_areas, windings, closed, errors, vertex_counts)


def _nested_input(
    polygons: Sequence[Sequence[Sequence[float]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    polygon_count = len(polygons)
    counts = [len(polygon) for polygon in polygons]
    total_vertices = sum(counts)
    coords = np.empty((total_vertices, 2), dtype=np.float64)
    errors = np.full(polygon_count, -1, dtype=np.int64)
    valid_offsets = [0]

    cursor = 0
    for polygon_index, polygon in enumerate(polygons):
        polygon_start = cursor
        for local_index, point in enumerate(polygon):
            try:
                if len(point) != 2:
                    raise ValueError
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError, OverflowError):
                errors[polygon_index] = local_index
                cursor = polygon_start
                break
            coords[cursor] = (x, y)
            cursor += 1
        else:
            valid_offsets.append(cursor)
            continue
        valid_offsets.append(cursor)

    return (
        coords[:cursor],
        np.asarray(valid_offsets, dtype=np.int64),
        errors,
        np.asarray(counts, dtype=np.int64),
    )


def _record_nonfinite(coords: np.ndarray, offsets: np.ndarray, errors: np.ndarray) -> None:
    if coords.size == 0:
        return
    bad_vertices = np.nonzero(~np.isfinite(coords).all(axis=1))[0]
    if bad_vertices.size == 0:
        return
    polygon_indices = np.searchsorted(offsets[1:], bad_vertices, side="left")
    for vertex, polygon_index in zip(bad_vertices, polygon_indices):
        if errors[polygon_index] == -1:
            errors[polygon_index] = int(vertex - offsets[polygon_index])


def _edge_is_finite(coords: np.ndarray, vertex_index: int, next_index: int) -> bool:
    with np.errstate(over="ignore", invalid="ignore"):
        cross = (
            coords[vertex_index, 0] * coords[next_index, 1]
            - coords[vertex_index, 1] * coords[next_index, 0]
        )
    return bool(math.isfinite(float(cross)))


def _record_overflow(
    coords: np.ndarray,
    offsets: np.ndarray,
    errors: np.ndarray,
    valid_indices: np.ndarray,
    closed: np.ndarray,
) -> None:
    for polygon_index in valid_indices:
        polygon_index = int(polygon_index)
        start = int(offsets[polygon_index])
        current = coords[start:offsets[polygon_index + 1]]
        if float(np.max(np.abs(current))) < math.sqrt(sys.float_info.max) / 2.0:
            continue
        edge_count = int(
            offsets[polygon_index + 1]
            - start
            - (1 if closed[polygon_index] else 0)
        )
        for local_index in range(edge_count):
            vertex_index = start + local_index
            next_index = start if local_index + 1 == edge_count else vertex_index + 1
            if not _edge_is_finite(coords, vertex_index, next_index):
                errors[polygon_index] = local_index
                break


def _exact_sum(coords: np.ndarray, start: int, edge_count: int) -> Fraction:
    """Compute the exact rational shoelace sum for one polygon."""
    exact_sum = Fraction(0)
    for local_index in range(edge_count):
        vertex_index = start + local_index
        next_index = start if local_index + 1 == edge_count else vertex_index + 1
        exact_sum += (
            Fraction(float(coords[vertex_index, 0]))
            * Fraction(float(coords[next_index, 1]))
            - Fraction(float(coords[vertex_index, 1]))
            * Fraction(float(coords[next_index, 0]))
        )
    return exact_sum


def _fraction_sign(value: Fraction) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _exact_winding(coords: np.ndarray, start: int, edge_count: int) -> int:
    return _fraction_sign(_exact_sum(coords, start, edge_count))


def _flat_batch(
    coords: np.ndarray,
    offsets: np.ndarray,
    errors: np.ndarray,
    original_counts: Optional[np.ndarray] = None,
) -> AreaResult:
    polygon_count = offsets.size - 1
    signed_areas = np.full(polygon_count, math.nan, dtype=np.float64)
    absolute_areas = np.full(polygon_count, math.nan, dtype=np.float64)
    windings = np.zeros(polygon_count, dtype=np.int8)
    closed = np.zeros(polygon_count, dtype=np.bool_)
    vertex_counts = (
        original_counts
        if original_counts is not None
        else np.diff(offsets)
    )

    empty = (vertex_counts == 0) & (errors == -1)
    errors[empty] = 0
    _record_nonfinite(coords, offsets, errors)
    valid = errors == -1
    valid_indices = np.nonzero(valid)[0]
    if valid_indices.size == 0:
        return AreaResult(signed_areas, absolute_areas, windings, closed, errors, vertex_counts)

    starts = offsets[:-1]
    ends = offsets[1:]
    first_x = coords[starts[valid], 0]
    first_y = coords[starts[valid], 1]
    last_x = coords[ends[valid] - 1, 0]
    last_y = coords[ends[valid] - 1, 1]
    closed_valid = (vertex_counts[valid] > 1) & (first_x == last_x) & (first_y == last_y)
    closed[valid] = closed_valid
    _record_overflow(coords, offsets, errors, valid_indices, closed)
    valid = errors == -1
    valid_indices = np.nonzero(valid)[0]
    if valid_indices.size == 0:
        return AreaResult(signed_areas, absolute_areas, windings, closed, errors, vertex_counts)

    sums = np.zeros(polygon_count, dtype=np.float64)
    for polygon_index in valid_indices:
        polygon_index = int(polygon_index)
        start = int(starts[polygon_index])
        end = int(ends[polygon_index])
        vertex_count = int(vertex_counts[polygon_index])
        edge_count = end - start - (1 if closed[polygon_index] else 0)
        if vertex_count == 1:
            continue
        if vertex_count == 2:
            sums[polygon_index] = 0.0
            continue

        if not closed[polygon_index]:
            if vertex_count == 3:
                cross_values = [
                    coords[start, 0] * coords[start + 1, 1]
                    - coords[start, 1] * coords[start + 1, 0],
                    coords[start + 1, 0] * coords[start + 2, 1]
                    - coords[start + 1, 1] * coords[start + 2, 0],
                    coords[start + 2, 0] * coords[start, 1]
                    - coords[start + 2, 1] * coords[start, 0],
                ]
                sums[polygon_index] = math.fsum(cross_values)
                continue

        def cross_terms():
            for local_index in range(edge_count):
                vertex_index = start + local_index
                next_index = vertex_index + 1 if local_index + 1 < edge_count else start
                yield (
                    coords[vertex_index, 0] * coords[next_index, 1]
                    - coords[vertex_index, 1] * coords[next_index, 0]
                )

        sums[polygon_index] = math.fsum(cross_terms())

    for polygon_index in valid_indices:
        polygon_index = int(polygon_index)
        if sums[polygon_index] != 0.0:
            windings[polygon_index] = 1 if sums[polygon_index] > 0.0 else -1
        elif vertex_counts[polygon_index] > 2:
            start = int(starts[polygon_index])
            edge_count = int(
                ends[polygon_index] - start - (1 if closed[polygon_index] else 0)
            )
            windings[polygon_index] = _exact_winding(coords, start, edge_count)

        # A cheap relative screen limits exact checks to cancellation cases.
        # The second, coordinate-scale bound decides whether the rounded sum
        # is close enough to zero for its sign to be unreliable.
        relative_magnitude = abs(sums[polygon_index]) / max(
            1.0,
            abs(coords[starts[polygon_index], 0]),
            abs(coords[starts[polygon_index], 1]),
        )
        if windings[polygon_index] != 0 and relative_magnitude < 1e-6:
            start = int(starts[polygon_index])
            edge_count = int(
                ends[polygon_index] - start - (1 if closed[polygon_index] else 0)
            )
            current = coords[start:start + edge_count + 1]
            max_coordinate = float(np.max(np.abs(current)))
            with np.errstate(over="ignore"):
                cross_magnitude_bound = float(
                    np.float64(2.0) * np.float64(max_coordinate) ** 2
                )
            error_bound = 2.0 * edge_count * math.ulp(cross_magnitude_bound)
            if abs(sums[polygon_index]) <= error_bound:
                windings[polygon_index] = _exact_winding(coords, start, edge_count)

    signed_valid = sums[valid] / 2.0
    signed_areas[valid] = signed_valid
    absolute_areas[valid] = np.abs(signed_valid)
    return AreaResult(signed_areas, absolute_areas, windings, closed, errors, vertex_counts)


def polygon_area_batch(
    polygons: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    coords: Optional[np.ndarray] = None,
    offsets: Optional[np.ndarray] = None,
) -> AreaResult:
    """Compute polygon batch results.

    Nested Python polygons are copied into a flat coordinate array once.  The
    flat ``coords``/``offsets`` API does not copy coordinates and uses bounded
    block temporaries instead of allocating an edge array the size of input.
    """
    if polygons is not None:
        flat_coords, flat_offsets, errors, original_counts = _nested_input(polygons)
        return _flat_batch(flat_coords, flat_offsets, errors, original_counts)

    if coords is None or offsets is None:
        raise ValueError("provide either polygons or both coords and offsets")

    coords_array = np.asarray(coords, dtype=np.float64)
    offsets_array = np.asarray(offsets, dtype=np.int64)
    if coords_array.ndim != 2 or coords_array.shape[1] != 2:
        raise ValueError("coords must have shape (vertex_count, 2)")
    if offsets_array.ndim != 1 or offsets_array[0] != 0:
        raise ValueError("offsets must be one-dimensional and start at 0")
    if offsets_array[-1] != coords_array.shape[0]:
        raise ValueError("offsets must end at the coordinate count")
    if np.any(np.diff(offsets_array) < 0):
        raise ValueError("offsets must be nondecreasing")

    errors = np.full(offsets_array.size - 1, -1, dtype=np.int64)
    return _flat_batch(coords_array, offsets_array, errors)


class BatchPolygonArea:
    """Stateless batch API for repeated independent calls."""

    def area_batch(self, *args, **kwargs) -> AreaResult:
        return polygon_area_batch(*args, **kwargs)

    def reference(self, polygons: Sequence[Sequence[Sequence[float]]]) -> AreaResult:
        return polygon_area_reference(polygons)


# Functional shorthand matching the module's batch vocabulary.
batch_polygon_area = polygon_area_batch
