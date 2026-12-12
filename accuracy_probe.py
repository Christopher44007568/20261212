#!/usr/bin/env python3
"""Differential accuracy probe against the Decimal reference."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

from cubic_spline import Spline
from tests.reference import ReferenceSpline


ROOT = Path(__file__).resolve().parent


def _case(
    points: list[tuple[float, float]],
    queries: list[float],
    *,
    mode: str,
    left_derivative: float | None = None,
    right_derivative: float | None = None,
) -> dict[str, object]:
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
    restored = Spline.from_bytes(spline.to_bytes())
    max_value = 0.0
    max_derivative = 0.0
    max_normalized = 0.0
    max_restore_delta = 0.0
    for x in queries:
        expected = reference.evaluate(x)
        expected_value = float(expected["value"])
        expected_derivative = float(expected["derivative"])
        actual = spline.evaluate(x)
        saved = restored.evaluate(x)
        value_error = abs(actual.value - expected_value)
        derivative_error = abs(actual.derivative - expected_derivative)
        max_value = max(max_value, value_error)
        max_derivative = max(max_derivative, derivative_error)
        max_normalized = max(
            max_normalized,
            derivative_error / max(1.0, abs(expected_derivative)),
        )
        max_restore_delta = max(
            max_restore_delta,
            abs(actual.value - saved.value),
            abs(actual.derivative - saved.derivative),
        )
    start, end = spline.domain
    left_expected = reference.evaluate(start)
    right_expected = reference.evaluate(end)
    restored_left = restored.evaluate(start)
    restored_right = restored.evaluate(end)
    boundary_signs = (
        math.copysign(1.0, restored_left.derivative)
        == math.copysign(1.0, float(left_expected["derivative"]))
        and math.copysign(1.0, restored_right.derivative)
        == math.copysign(1.0, float(right_expected["derivative"]))
    )
    return {
        "mode": mode,
        "controls": len(points),
        "queries": len(queries),
        "max_value_error": max_value,
        "max_derivative_error": max_derivative,
        "max_normalized_derivative_error": max_normalized,
        "max_restore_delta": max_restore_delta,
        "restore_identity_preserved": restored.identity == spline.identity,
        "restore_boundary_signs_preserved": boundary_signs,
    }


def main() -> int:
    random.seed(20261212)
    cases: list[dict[str, object]] = []

    xs = sorted(random.sample(range(0, 500), 80))
    natural_points = [
        (
            index * 0.01,
            math.sin(index * 0.13) * 3.0 + math.cos(index * 0.031) * 0.75,
        )
        for index in xs
    ]
    start, end = natural_points[0][0], natural_points[-1][0]
    natural_queries = [start, end]
    natural_queries.extend(x for x, _ in natural_points)
    natural_queries.extend(
        start + (end - start) * index / 12000 for index in range(12001)
    )
    cases.append(_case(natural_points, natural_queries, mode="natural"))

    clamped_points = sorted(
        {
            (
                index * 0.01,
                math.sin(index * 0.7) * 20.0
                + (5.0 if index % 13 == 0 else 0.0),
            )
            for index in range(101)
        }
    )
    start, end = clamped_points[0][0], clamped_points[-1][0]
    clamped_queries = [start, end]
    clamped_queries.extend(
        start + (end - start) * index / 12000 for index in range(12001)
    )
    cases.append(
        _case(
            clamped_points,
            clamped_queries,
            mode="clamped",
            left_derivative=3.0,
            right_derivative=-2.0,
        )
    )

    duplicate_points: list[tuple[float, float]] = []
    for index in range(120):
        x = index * 0.0025
        y = 1000.0 * math.sin(3.1 * index) + (
            8000.0 if index % 19 == 0 else 0.0
        )
        duplicate_points.append((x, y))
        if index % 11 == 0:
            duplicate_points.append((x, y))
        if index % 37 == 0:
            duplicate_points.append((x, y))
    start, end = duplicate_points[0][0], duplicate_points[-1][0]
    duplicate_queries = [start, end]
    duplicate_queries.extend(x for x, _ in duplicate_points)
    duplicate_queries.extend(
        start + (end - start) * random.random() for _ in range(12000)
    )
    cases.append(
        _case(duplicate_points, duplicate_queries, mode="natural")
    )

    maximum_value = max(float(case["max_value_error"]) for case in cases)
    maximum_derivative = max(float(case["max_derivative_error"]) for case in cases)
    maximum_normalized = max(
        float(case["max_normalized_derivative_error"]) for case in cases
    )
    all_identities = all(bool(case["restore_identity_preserved"]) for case in cases)
    all_signs = all(
        bool(case["restore_boundary_signs_preserved"]) for case in cases
    )
    passed = (
        maximum_value < 1e-9
        and maximum_derivative < 1e-9
        and maximum_normalized < 1e-9
        and all_identities
        and all_signs
    )
    report = {
        "schema_version": "cubic-spline-accuracy/1",
        "passed": passed,
        "max_value_error": maximum_value,
        "max_derivative_error": maximum_derivative,
        "max_normalized_derivative_error": maximum_normalized,
        "restore_identity_preserved": all_identities,
        "restore_boundary_signs_preserved": all_signs,
        "cases": cases,
        "gates": {
            "max_absolute_error": 1e-9,
            "max_normalized_derivative_error": 1e-9,
        },
    }
    output = ROOT / "artifacts" / "accuracy-report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
