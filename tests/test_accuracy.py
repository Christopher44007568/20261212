from __future__ import annotations

import math
import random
import unittest

from cubic_spline import QueryState, Spline
from tests.reference import ReferenceSpline


class AccuracyTests(unittest.TestCase):
    def assert_matches_reference(
        self,
        points: list[tuple[float, float]],
        queries: list[float],
        *,
        mode: str = "natural",
        left_derivative: float | None = None,
        right_derivative: float | None = None,
        absolute_limit: float = 1e-9,
        derivative_absolute_limit: float | None = None,
        normalized_limit: float = 1e-9,
    ) -> None:
        reference = ReferenceSpline(
            points,
            mode=mode,
            left_derivative=left_derivative,
            right_derivative=right_derivative,
        )
        spline = Spline(
            points,
            boundary=mode,
            left_derivative=left_derivative,
            right_derivative=right_derivative,
        )
        maximum_value = 0.0
        maximum_derivative = 0.0
        maximum_normalized_derivative = 0.0
        for x in queries:
            actual = spline.evaluate(x)
            expected = reference.evaluate(x)
            expected_value = float(expected["value"])
            expected_derivative = float(expected["derivative"])
            value_error = abs(actual.value - expected_value)
            derivative_error = abs(actual.derivative - expected_derivative)
            maximum_value = max(maximum_value, value_error)
            maximum_derivative = max(maximum_derivative, derivative_error)
            maximum_normalized_derivative = max(
                maximum_normalized_derivative,
                derivative_error / max(1.0, abs(expected_derivative)),
            )
            self.assertEqual(actual.interval_index, expected["interval_index"])
            self.assertEqual(actual.interval_state.name, "ACTIVE")
        self.assertLessEqual(maximum_value, absolute_limit)
        self.assertLessEqual(
            maximum_derivative,
            absolute_limit if derivative_absolute_limit is None
            else derivative_absolute_limit,
        )
        self.assertLessEqual(maximum_normalized_derivative, normalized_limit)
        self.assertEqual(spline.boundary_mode.name.lower(), mode)

    def test_natural_random_controls(self) -> None:
        random.seed(20261212)
        xs = sorted(random.sample(range(0, 500), 80))
        points = [
            (
                index * 0.01,
                math.sin(index * 0.13) * 3.0
                + math.cos(index * 0.031) * 0.75
                + index * 0.002,
            )
            for index in xs
        ]
        start = points[0][0]
        end = points[-1][0]
        queries = [start, end]
        queries.extend(x for x, _ in points)
        queries.extend(start + (end - start) * index / 20000 for index in range(20001))
        self.assert_matches_reference(points, queries)

    def test_clamped_boundary_derivatives_are_exact(self) -> None:
        points = sorted(
            {
                (
                    index * 0.01,
                    math.sin(index * 0.7) * 20.0 + (5.0 if index % 13 == 0 else 0.0),
                )
                for index in range(101)
            }
        )
        spline = Spline(
            points,
            boundary="clamped",
            left_derivative=3.0,
            right_derivative=-2.0,
        )
        start, end = spline.domain
        self.assertAlmostEqual(spline.evaluate(start).derivative, 3.0, delta=1e-12)
        self.assertAlmostEqual(spline.evaluate(end).derivative, -2.0, delta=1e-12)
        queries = [start + (end - start) * index / 10000 for index in range(10001)]
        self.assert_matches_reference(
            points,
            queries,
            mode="clamped",
            left_derivative=3.0,
            right_derivative=-2.0,
        )

    def test_duplicate_empty_interval_and_extreme_curvature(self) -> None:
        points: list[tuple[float, float]] = []
        for index in range(120):
            x = index * 0.0025
            y = 1000.0 * math.sin(3.1 * index) + (8000.0 if index % 19 == 0 else 0.0)
            points.append((x, y))
            if index % 11 == 0:
                points.append((x, y))
            if index % 37 == 0:
                points.append((x, y))
        spline = Spline(points)
        start, end = spline.domain
        queries: list[float] = []
        for point in points:
            queries.extend([point[0], min(end, point[0] + 0.00125)])
        random.seed(4)
        queries.extend(start + (end - start) * random.random() for _ in range(10000))
        self.assertGreater(spline.empty_interval_count, 0)
        self.assert_matches_reference(points, queries)

    def test_extreme_amplitude_relative_accuracy(self) -> None:
        points = [
            (
                index * 2e-4,
                (1e6 if index % 7 == 0 else -1e6)
                + 1e3 * math.cos(index * 0.9),
            )
            for index in range(201)
        ]
        start, end = 0.0, points[-1][0]
        queries = [start + (end - start) * index / 12000 for index in range(12001)]
        self.assert_matches_reference(
            points,
            queries,
            absolute_limit=2e-9,
            derivative_absolute_limit=1e-6,
            normalized_limit=1e-9,
        )

    def test_breakpoint_continuity(self) -> None:
        points = [
            (0.0, 0.0),
            (0.2, 2.0),
            (0.2, 2.0),
            (0.2, 2.0),
            (0.4, -1.0),
            (0.7, 3.0),
            (1.0, 0.0),
        ]
        spline = Spline(points)
        knot = 0.2
        before = spline.evaluate(math.nextafter(knot, -math.inf))
        at = spline.evaluate(knot)
        after = spline.evaluate(math.nextafter(knot, math.inf))
        self.assertEqual(at.state, QueryState.AT_KNOT)
        self.assertLessEqual(abs(at.value - before.value), 1e-9)
        self.assertLessEqual(abs(at.value - after.value), 1e-9)
        self.assertLessEqual(abs(at.derivative - before.derivative), 1e-7)
        self.assertLessEqual(abs(at.derivative - after.derivative), 1e-7)
        self.assertNotEqual(at.interval_index, 1)
        self.assertNotEqual(at.interval_index, 2)
        self.assertEqual(spline.interval(1).state.name, "EMPTY")
        self.assertEqual(spline.interval(2).state.name, "EMPTY")


if __name__ == "__main__":
    unittest.main()
