"""Transformation helpers and differential invariant checks."""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .core import DistanceCorrelationResult, compute_distance_correlation
from .reference import reference_distance_correlation
from .sharding import DistanceCorrelationAuditor


@dataclass
class Check:
    name: str
    passed: bool
    expected: Any = None
    actual: Any = None
    absolute_error: Optional[float] = None
    tolerance: Optional[float] = None
    first_inconsistent_sample: Optional[dict[str, Any]] = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "expected": self.expected,
            "actual": self.actual,
            "absolute_error": self.absolute_error,
            "tolerance": self.tolerance,
            "first_inconsistent_sample": self.first_inconsistent_sample,
            "detail": self.detail,
        }


def orthogonal_matrix(seed: int, dimension: int) -> list[list[float]]:
    """Deterministic dense orthogonal matrix from seeded Gram-Schmidt."""
    rng = random.Random(seed)
    rows = [[rng.gauss(0.0, 1.0) for _ in range(dimension)] for _ in range(dimension)]
    orthonormal: list[list[float]] = []
    for row in rows:
        vector = list(row)
        for basis in orthonormal:
            coefficient = sum(a * b for a, b in zip(vector, basis))
            vector = [a - coefficient * b for a, b in zip(vector, basis)]
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 1e-14:
            raise RuntimeError("failed to construct orthogonal rotation matrix")
        orthonormal.append([value / norm for value in vector])
    return orthonormal


def apply_linear_map(rows: Sequence[Sequence[float]], matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Apply ``z_i = x_i @ matrix.T`` where each matrix row is an output basis."""
    output_dim = len(matrix)
    return [
        [sum(value * matrix[output][column] for column, value in enumerate(row)) for output in range(output_dim)]
        for row in rows
    ]


def rotate_rows(rows: Sequence[Sequence[float]], matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    return apply_linear_map(rows, matrix)


def scale_rows(rows: Sequence[Sequence[float]], factor: float) -> list[list[float]]:
    return [[value * factor for value in row] for row in rows]


def permute_rows(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    permutation: Sequence[int],
) -> tuple[list[list[float]], list[list[float]]]:
    if sorted(permutation) != list(range(len(x))):
        raise ValueError("permutation must contain every sample index exactly once")
    return (
        [list(x[index]) for index in permutation],
        [list(y[index]) for index in permutation],
    )


def shard_slices(n: int, sizes: Sequence[int]) -> list[tuple[int, int]]:
    if sum(sizes) != n or any(size <= 0 for size in sizes):
        raise ValueError("shard sizes must be positive and sum to n")
    slices: list[tuple[int, int]] = []
    start = 0
    for size in sizes:
        slices.append((start, start + size))
        start += size
    return slices


def result_value(result: DistanceCorrelationResult) -> float:
    return float(result.distance_correlation)


def compare_scalar(
    name: str,
    actual: float,
    expected: float,
    *,
    tolerance: float = 1e-9,
) -> Check:
    error = abs(float(actual) - float(expected))
    return Check(
        name=name,
        passed=error <= tolerance,
        expected=expected,
        actual=actual,
        absolute_error=error,
        tolerance=tolerance,
    )


def first_row_mismatch(
    expected_rows: Sequence[Sequence[float]],
    actual_rows: Sequence[Sequence[float]],
    *,
    sample_ids: Optional[Sequence[Any]] = None,
    actual_by_id: Optional[dict[Any, Sequence[float]]] = None,
    tolerance: float = 1e-12,
) -> Optional[dict[str, Any]]:
    """Return the first sample whose vector differs beyond tolerance."""
    if sample_ids is not None and actual_by_id is not None:
        for index, sample_id in enumerate(sample_ids):
            if sample_id not in actual_by_id:
                return {"index": index, "sample_id": sample_id, "reason": "missing_sample_id"}
            actual = actual_by_id[sample_id]
            expected = expected_rows[index]
            error = max(abs(a - b) for a, b in zip(expected, actual))
            if error > tolerance:
                return {
                    "index": index,
                    "sample_id": sample_id,
                    "reason": "vector_mismatch",
                    "max_abs_error": error,
                }
        return None

    for index, (expected, actual) in enumerate(zip(expected_rows, actual_rows)):
        if len(expected) != len(actual):
            return {"index": index, "reason": "dimension_mismatch", "expected_dimension": len(expected), "actual_dimension": len(actual)}
        error = max(abs(a - b) for a, b in zip(expected, actual))
        if error > tolerance:
            return {"index": index, "reason": "vector_mismatch", "max_abs_error": error}
    if len(expected_rows) != len(actual_rows):
        return {
            "index": min(len(expected_rows), len(actual_rows)),
            "reason": "sample_count_mismatch",
            "expected_count": len(expected_rows),
            "actual_count": len(actual_rows),
        }
    return None


def run_invariant_suite(
    x: Sequence[Sequence[float]],
    y: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-9,
    rotation_seed: int = 50070,
    scales: Sequence[float] = (1e-9, 1e-6, 0.37, 7.3, 1e6, 1e9),
    shard_sizes: Sequence[int] = (17, 31, 1),
    threads: int = 1,
) -> dict[str, Any]:
    """Run reference parity and the rotation/scale/order/shard invariants."""
    checks: list[Check] = []
    base = compute_distance_correlation(x, y, threads=threads)
    reference = reference_distance_correlation(x, y)
    checks.append(
        compare_scalar(
            "high_precision_reference_parity",
            base.distance_correlation,
            float(reference["distance_correlation"]),
            tolerance=tolerance,
        )
    )
    checks.append(
        Check(
            name="dimension_identity",
            passed=base.dimension_identity.identity == reference["dimension_identity"]["identity"],
            expected=reference["dimension_identity"]["identity"],
            actual=base.dimension_identity.identity,
        )
    )

    if len(x) >= 2 and len(x[0]) > 0:
        matrix = orthogonal_matrix(rotation_seed, len(x[0]))
        rotated_x = rotate_rows(x, matrix)
        rotated = compute_distance_correlation(rotated_x, y, threads=threads)
        checks.append(
            compare_scalar(
                "coordinate_rotation_invariance",
                rotated.distance_correlation,
                base.distance_correlation,
                tolerance=max(tolerance, 1e-10),
            )
        )
        rotated_ref = reference_distance_correlation(rotated_x, y)
        checks.append(
            compare_scalar(
                "rotated_high_precision_parity",
                rotated.distance_correlation,
                float(rotated_ref["distance_correlation"]),
                tolerance=tolerance,
            )
        )

    for factor in scales:
        scaled_x = scale_rows(x, factor)
        scaled_y = scale_rows(y, factor)
        scaled = compute_distance_correlation(scaled_x, scaled_y, threads=threads)
        checks.append(
            compare_scalar(
                f"uniform_scale_invariance_x{factor:g}",
                scaled.distance_correlation,
                base.distance_correlation,
                tolerance=max(tolerance, 1e-10),
            )
        )

    n = len(x)
    if n >= 2:
        rng = random.Random(rotation_seed + 1)
        permutation = list(range(n))
        rng.shuffle(permutation)
        perm_x, perm_y = permute_rows(x, y, permutation)
        permuted = compute_distance_correlation(perm_x, perm_y, threads=threads)
        checks.append(
            compare_scalar(
                "paired_row_permutation_invariance",
                permuted.distance_correlation,
                base.distance_correlation,
                tolerance=max(tolerance, 1e-12),
            )
        )

        sizes = list(shard_sizes)
        if sum(sizes) != n:
            if n <= len(sizes):
                sizes = [1] * n
            else:
                base_size = n // len(sizes)
                sizes = [base_size] * len(sizes)
                sizes[0] += n - sum(sizes)
        slices = shard_slices(n, sizes)
        shards = []
        for index, (start, stop) in enumerate(slices):
            shards.append(
                {
                    "shard_id": f"shard-{index:03d}",
                    "x": x[start:stop],
                    "y": y[start:stop],
                }
            )
        rng.shuffle(shards)
        auditor = DistanceCorrelationAuditor(threads=threads)
        auditor.add_shards(shards)
        merged = auditor.finish()
        checks.append(
            compare_scalar(
                "out_of_order_shard_merge_parity",
                merged.distance_correlation,
                base.distance_correlation,
                tolerance=max(tolerance, 1e-12),
            )
        )
        checks.append(
            Check(
                name="all_shard_tail_samples_retained",
                passed=merged.valid_sample_count == n
                and merged.statistics["sharding"]["accepted_sample_count"] == n,
                expected=n,
                actual=merged.valid_sample_count,
            )
        )

    passed = all(check.passed for check in checks)
    first_failure = next((check.to_dict() for check in checks if not check.passed), None)
    return {
        "passed": passed,
        "first_inconsistent_sample": first_failure.get("first_inconsistent_sample") if first_failure else None,
        "first_failed_check": first_failure,
        "checks": [check.to_dict() for check in checks],
        "base_result": base.to_dict(),
        "reference": reference,
    }
