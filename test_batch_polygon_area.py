import copy
import math
import sys

import numpy as np
import pytest

from batch_polygon_area import (
    AreaResult,
    BatchPolygonArea,
    polygon_area_batch,
    polygon_area_reference,
)


def assert_same_result(actual: AreaResult, expected: AreaResult):
    np.testing.assert_array_equal(actual.errors, expected.errors)
    np.testing.assert_array_equal(actual.vertex_counts, expected.vertex_counts)
    np.testing.assert_array_equal(actual.windings, expected.windings)
    np.testing.assert_array_equal(actual.closed, expected.closed)
    assert np.array_equal(actual.signed_areas, expected.signed_areas, equal_nan=True)
    assert np.array_equal(actual.absolute_areas, expected.absolute_areas, equal_nan=True)


def check(polygons):
    actual = polygon_area_batch(polygons)
    expected = polygon_area_reference(polygons)
    assert_same_result(actual, expected)
    return actual


def test_empty_single_point_and_collinear_polygons():
    polygons = [
        [],
        [[3.0, 4.0]],
        [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
    ]
    result = check(polygons)
    assert result.errors.tolist() == [0, -1, -1, -1]
    assert result.windings.tolist() == [0, 0, 0, 0]
    assert result.closed.tolist() == [False, False, False, False]
    assert math.isnan(result.signed_areas[0])
    assert math.isnan(result.absolute_areas[0])
    np.testing.assert_array_equal(result.signed_areas[1:], [0.0, 0.0, 0.0])


def test_two_vertex_polygon_has_zero_area_without_being_treated_as_error():
    result = check(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [1.0, 2.0]],
        ]
    )
    assert result.errors.tolist() == [-1, -1]
    assert result.signed_areas.tolist() == [0.0, 0.0]
    assert result.windings.tolist() == [0, 0]
    assert result.closed.tolist() == [False, True]


def test_repeated_first_point_counts_once_and_preserves_identity():
    open_square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    closed_square = copy.deepcopy(open_square) + [[0.0, 0.0]]

    result = check([open_square, closed_square])
    assert result.signed_areas.tolist() == [1.0, 1.0]
    assert result.absolute_areas.tolist() == [1.0, 1.0]
    assert result.closed.tolist() == [False, True]
    assert result.errors.tolist() == [-1, -1]


def test_reverse_winding_does_not_mutate_caller():
    ccw = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
    cw = [point[:] for point in reversed(ccw)]
    original = copy.deepcopy([ccw, cw])

    result = check([ccw, cw])
    assert result.signed_areas.tolist() == [4.0, -4.0]
    assert result.absolute_areas.tolist() == [4.0, 4.0]
    assert result.windings.tolist() == [1, -1]
    assert [ccw, cw] == original


def test_equal_area_still_distinguishes_winding_and_endpoint_identity():
    ccw = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    cw = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
    closed_cw = cw + [[0.0, 0.0]]

    result = check([ccw, cw, closed_cw])
    assert result.absolute_areas.tolist() == [1.0, 1.0, 1.0]
    assert result.windings.tolist() == [1, -1, -1]
    assert result.closed.tolist() == [False, False, True]


def test_near_cancellation_uses_exact_winding_even_when_float_sum_has_sign():
    polygon = [
        [-25071.09673632734, -27295.05486405499],
        [-172045.30502333256, 28.1812699163588],
        [-25071.09673632734, -27295.054864054993],
    ]
    result = check([polygon])
    assert result.signed_areas[0] < 0.0
    assert result.windings[0] == 1


def test_empty_batch_and_consecutive_calls_are_stateless():
    processor = BatchPolygonArea()
    first_polygons = [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]]
    first = processor.area_batch(first_polygons)
    empty = processor.area_batch([])
    second = processor.area_batch(first_polygons)

    assert empty.signed_areas.size == 0
    assert empty.absolute_areas.size == 0
    assert empty.windings.size == 0
    assert empty.closed.size == 0
    assert empty.errors.size == 0
    assert empty.vertex_counts.size == 0
    assert_same_result(first, second)
    assert_same_result(empty, polygon_area_reference([]))


@pytest.mark.parametrize("tail_size", [1, 2, 3, 4095, 4096, 4097, 8191, 8193])
def test_tail_polygon_does_not_reuse_previous_state(tail_size):
    rng = np.random.default_rng(20261212)
    leading = rng.uniform(-100.0, 100.0, size=(tail_size, 2)).tolist()
    tail = [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0], [0.0, 0.0]]
    polygons = [leading, tail]

    result = check(polygons)
    assert result.closed.tolist() == [False, True]
    assert result.signed_areas[1] == 6.0
    assert result.windings[1] == 1


def test_nonfinite_points_report_errors_without_dropping_empty_errors():
    polygons = [
        [],
        [[0.0, 0.0], [float("nan"), 1.0], [1.0, 1.0]],
        [[0.0, 0.0], [1.0, float("inf")]],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
    ]
    result = check(polygons)
    assert result.errors.tolist() == [0, 1, 1, -1]
    assert math.isnan(result.signed_areas[1])
    assert math.isnan(result.absolute_areas[2])
    assert result.closed.tolist() == [False, False, False, False]


def test_finite_coordinates_with_overflowing_cross_product_are_errors():
    huge = sys.float_info.max
    polygons = [
        [[huge, 0.0], [0.0, huge], [1.0, 1.0]],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
    ]

    result = check(polygons)

    assert result.errors.tolist() == [0, -1]
    assert math.isnan(result.signed_areas[0])
    assert result.signed_areas[1] == 0.5


def test_malformed_point_reports_error_and_keeps_later_batch_entries():
    polygons = [
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0], [1.0]],
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
    ]
    result = check(polygons)

    assert result.errors.tolist() == [-1, 2, -1]
    assert result.vertex_counts.tolist() == [2, 3, 3]
    assert math.isnan(result.signed_areas[1])
    assert result.signed_areas[2] == 2.0


def test_flat_api_matches_nested_and_reference():
    polygons = [
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]],
        [[2.0, 2.0], [4.0, 2.0], [4.0, 5.0]],
        [],
    ]
    coords = np.asarray([point for polygon in polygons for point in polygon], dtype=np.float64)
    offsets = np.cumsum([0, *(len(polygon) for polygon in polygons)], dtype=np.int64)

    nested = polygon_area_batch(polygons)
    flat = polygon_area_batch(coords=coords, offsets=offsets)
    assert_same_result(flat, nested)
    assert_same_result(flat, polygon_area_reference(polygons))


def test_flat_api_does_not_mutate_coordinates():
    coords = np.array(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    offsets = np.array([0, 4], dtype=np.int64)
    original = coords.copy()

    polygon_area_batch(coords=coords, offsets=offsets)

    np.testing.assert_array_equal(coords, original)


def test_random_fuzz_matches_high_precision_reference():
    rng = np.random.default_rng(55)
    polygons = []
    for scale, count in [(1e-8, 40), (1.0, 80), (1e8, 40)]:
        for _ in range(count):
            vertex_count = int(rng.integers(1, 12))
            points = rng.normal(0.0, scale, size=(vertex_count, 2))
            if vertex_count > 2 and rng.random() < 0.4:
                points = np.vstack([points, points[0]])
            polygons.append(points.tolist())

    result = check(polygons)
    assert result.signed_areas.shape == (len(polygons),)


def test_throughput_at_least_8x():
    import time

    rng = np.random.default_rng(99)
    polygons = rng.uniform(-1000.0, 1000.0, size=(2000, 24, 2)).tolist()

    t0 = time.perf_counter()
    reference = polygon_area_reference(polygons)
    t1 = time.perf_counter()
    batch = polygon_area_batch(polygons)
    t2 = time.perf_counter()

    assert_same_result(batch, reference)
    assert (t1 - t0) / max(t2 - t1, 1e-12) >= 8.0


def _peak_rss_bytes():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024
    pytest.skip("VmHWM unavailable")


def test_flat_path_extra_memory_below_5_percent_of_coordinates():
    rng = np.random.default_rng(77)
    vertex_count = 200_000
    polygon_size = 25
    coords = rng.normal(0.0, 1000.0, size=(vertex_count, 2))
    offsets = np.arange(0, vertex_count + polygon_size, polygon_size, dtype=np.int64)
    offsets[-1] = vertex_count

    polygon_area_batch(coords=coords, offsets=offsets)
    before = _peak_rss_bytes()
    result = polygon_area_batch(coords=coords, offsets=offsets)
    after = _peak_rss_bytes()

    coordinate_bytes = coords.nbytes
    output_bytes = sum(
        array.nbytes
        for name, array in result.__dict__.items()
        if isinstance(array, np.ndarray)
    )
    extra = max(0, after - before - output_bytes)
    assert extra < 0.05 * coordinate_bytes

