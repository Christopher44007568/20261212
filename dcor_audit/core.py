"""Core distance-correlation API and JSON-safe result model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from .errors import DcorValidationError, DimensionMismatchError
from .native import NativeBuildError, compute_native

SCHEMA_VERSION = "dcor-audit-result/v1"
ZERO_TOLERANCE = 1e-12

STATUS_EMPTY = "empty"
STATUS_ONE_SAMPLE = "insufficient_samples"
STATUS_OK = "ok"
STATUS_X_CONSTANT = "x_constant"
STATUS_Y_CONSTANT = "y_constant"


@dataclass(frozen=True)
class DimensionIdentity:
    """Stable identity of the two coordinate spaces being compared."""

    x_dimension: int
    y_dimension: int
    coordinate_metric: str = "euclidean-l2"
    schema: str = "dcor-dimension-identity/v1"

    @property
    def identity(self) -> str:
        return f"x{self.x_dimension}_y{self.y_dimension}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "x_dimension": self.x_dimension,
            "y_dimension": self.y_dimension,
            "identity": self.identity,
            "coordinate_metric": self.coordinate_metric,
        }


@dataclass
class DistanceCorrelationResult:
    """Canonical report returned by :func:`compute_distance_correlation`."""

    distance_correlation: float
    distance_correlation_squared: float
    valid_sample_count: int
    dimension_identity: DimensionIdentity
    status: str
    zero_dependence: bool
    dependence_state: str
    estimable: bool
    first_inconsistent_sample: Optional[dict[str, Any]] = None
    statistics: dict[str, Any] = field(default_factory=dict)
    workspace: dict[str, Any] = field(default_factory=dict)
    backend: str = "cpp-streaming-long-accum"
    schema: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "distance_correlation": self.distance_correlation,
            "distance_correlation_squared": self.distance_correlation_squared,
            "valid_sample_count": self.valid_sample_count,
            "zero_dependence": self.zero_dependence,
            "dependence_state": self.dependence_state,
            "estimable": self.estimable,
            "status": self.status,
            "dimension_identity": self.dimension_identity.to_dict(),
            "first_inconsistent_sample": self.first_inconsistent_sample,
            "statistics": self.statistics,
            "workspace": self.workspace,
            "backend": self.backend,
        }

    def to_json(self, indent: int = 2) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


@dataclass
class NormalizedPair:
    x: list[list[float]]
    y: list[list[float]]
    sample_ids: Optional[list[Any]]
    x_dimension: int
    y_dimension: int


def _finite_float(value: Any, *, side: str, row_index: int, column_index: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DcorValidationError(
            f"{side} row {row_index} column {column_index} is not numeric: {value!r}",
            first_inconsistent_sample={
                "index": row_index,
                "side": side,
                "reason": "non_numeric_value",
                "column": column_index,
                "value": repr(value),
            },
        ) from exc
    if not math.isfinite(result):
        raise DcorValidationError(
            f"{side} row {row_index} column {column_index} must be finite",
            first_inconsistent_sample={
                "index": row_index,
                "side": side,
                "reason": "non_finite_value",
                "column": column_index,
            },
        )
    return result


def _coerce_matrix(
    data: Any,
    *,
    side: str,
    declared_dimension: Optional[int] = None,
) -> tuple[list[list[float]], int]:
    if data is None:
        raise DcorValidationError(f"{side} matrix is required")

    # NumPy arrays and other array-like objects expose tolist().
    if hasattr(data, "tolist") and callable(getattr(data, "tolist")):
        try:
            data = data.tolist()
        except Exception:
            pass

    if isinstance(data, dict):
        for key in ("vectors", "rows", "matrix", "coordinates"):
            if key in data:
                if key == "coordinates" and isinstance(data[key], (list, tuple)):
                    data = [data[key]]
                else:
                    data = data[key]
                break
        else:
            raise DcorValidationError(f"unsupported {side} matrix mapping")

    if not isinstance(data, (list, tuple)):
        try:
            data = list(data)
        except TypeError as exc:
            raise DcorValidationError(f"{side} matrix must be a sequence of vectors") from exc

    if len(data) == 0:
        dimension = int(declared_dimension or 0)
        if dimension < 0:
            raise DcorValidationError(f"{side} dimension cannot be negative")
        return [], dimension

    first = data[0]
    if isinstance(first, (int, float)) or not isinstance(first, (list, tuple, Iterable)):
        # A flat numeric sequence is one vector/sample.
        row = [
            _finite_float(value, side=side, row_index=0, column_index=column)
            for column, value in enumerate(data)
        ]
        return [row], len(row)

    rows: list[list[float]] = []
    expected_dim: Optional[int] = None
    for row_index, row in enumerate(data):
        if hasattr(row, "tolist") and callable(getattr(row, "tolist")):
            row = row.tolist()
        if not isinstance(row, (list, tuple)):
            raise DcorValidationError(
                f"{side} row {row_index} must be a vector",
                first_inconsistent_sample={
                    "index": row_index,
                    "side": side,
                    "reason": "row_not_vector",
                },
            )
        values = [
            _finite_float(value, side=side, row_index=row_index, column_index=column)
            for column, value in enumerate(row)
        ]
        if expected_dim is None:
            expected_dim = len(values)
            if declared_dimension is not None and declared_dimension != expected_dim:
                raise DimensionMismatchError(
                    f"{side} declared dimension {declared_dimension} does not match "
                    f"row dimension {expected_dim}",
                    first_inconsistent_sample={
                        "index": row_index,
                        "side": side,
                        "reason": "declared_dimension_mismatch",
                        "declared_dimension": declared_dimension,
                        "actual_dimension": expected_dim,
                    },
                )
        elif len(values) != expected_dim:
            raise DimensionMismatchError(
                f"{side} row {row_index} has dimension {len(values)}, "
                f"expected {expected_dim}",
                first_inconsistent_sample={
                    "index": row_index,
                    "side": side,
                    "reason": "dimension_mismatch",
                    "actual_dimension": len(values),
                    "expected_dimension": expected_dim,
                },
            )
        rows.append(values)

    assert expected_dim is not None
    if declared_dimension is not None and declared_dimension != expected_dim:
        raise DimensionMismatchError(
            f"{side} declared dimension {declared_dimension} does not match {expected_dim}"
        )
    return rows, expected_dim


def normalize_pair(
    x: Any,
    y: Any,
    *,
    x_dimension: Optional[int] = None,
    y_dimension: Optional[int] = None,
    sample_ids: Optional[Sequence[Any]] = None,
) -> NormalizedPair:
    x_rows, x_dim = _coerce_matrix(x, side="x", declared_dimension=x_dimension)
    y_rows, y_dim = _coerce_matrix(y, side="y", declared_dimension=y_dimension)
    n_x, n_y = len(x_rows), len(y_rows)

    if n_x != n_y:
        index = min(n_x, n_y)
        raise DcorValidationError(
            f"X has {n_x} paired samples but Y has {n_y}",
            first_inconsistent_sample={
                "index": index,
                "sample_id": None,
                "reason": "sample_count_mismatch",
                "x_count": n_x,
                "y_count": n_y,
            },
        )

    ids = list(sample_ids) if sample_ids is not None else None
    if ids is not None and len(ids) != n_x:
        raise DcorValidationError(
            f"sample_ids has {len(ids)} entries but pair has {n_x} samples",
            first_inconsistent_sample={
                "index": min(len(ids), n_x),
                "reason": "sample_id_count_mismatch",
                "id_count": len(ids),
                "sample_count": n_x,
            },
        )

    return NormalizedPair(x_rows, y_rows, ids, x_dim, y_dim)


def _flatten(rows: Sequence[Sequence[float]]) -> list[float]:
    return [value for row in rows for value in row]


class _KahanSum:
    __slots__ = ("total", "compensation")

    def __init__(self) -> None:
        self.total = 0.0
        self.compensation = 0.0

    def add(self, value: float) -> None:
        adjusted = value - self.compensation
        updated = self.total + adjusted
        self.compensation = (updated - self.total) - adjusted
        self.total = updated


def compute_python_kernel(pair: NormalizedPair) -> dict[str, Any]:
    """Dependency-free reference kernel used when the native library is absent."""
    x = pair.x
    y = pair.y
    n = len(x)
    p = pair.x_dimension
    q = pair.y_dimension
    row_x = [0.0] * n
    row_y = [0.0] * n

    for i in range(n):
        rx = _KahanSum()
        ry = _KahanSum()
        for j in range(n):
            ax = math.sqrt(sum((x[i][k] - x[j][k]) ** 2 for k in range(p)))
            by = math.sqrt(sum((y[i][k] - y[j][k]) ** 2 for k in range(q)))
            rx.add(ax)
            ry.add(by)
        row_x[i] = rx.total
        row_y[i] = ry.total

    grand_x = sum(row_x) / (n * n)
    grand_y = sum(row_y) / (n * n)
    cross = _KahanSum()
    xx = _KahanSum()
    yy = _KahanSum()
    for i in range(n):
        row_mean_x_i = row_x[i] / n
        row_mean_y_i = row_y[i] / n
        for j in range(n):
            ax = math.sqrt(sum((x[i][k] - x[j][k]) ** 2 for k in range(p)))
            by = math.sqrt(sum((y[i][k] - y[j][k]) ** 2 for k in range(q)))
            centered_x = ax - row_mean_x_i - row_x[j] / n + grand_x
            centered_y = by - row_mean_y_i - row_y[j] / n + grand_y
            cross.add(centered_x * centered_y)
            xx.add(centered_x * centered_x)
            yy.add(centered_y * centered_y)

    return {
        "status_code": 0,
        "value": 0.0,
        "squared": 0.0,
        "cross_sum": cross.total,
        "x_self_sum": xx.total,
        "y_self_sum": yy.total,
        "x_distance_total": sum(row_x),
        "y_distance_total": sum(row_y),
        "ordered_pairs": n * n,
        "unordered_pairs": n * (n - 1) // 2,
        "threads": 1,
        "error": "",
        "backend": "python-kahan-float64",
    }


def _workspace_report(n: int, x_dim: int, y_dim: int, backend: str) -> dict[str, Any]:
    n_squared_bytes = max(1, n * n * 8)
    if backend.startswith("cpp"):
        # Two float64 row-sum arrays. Per-thread long-double reductions are
        # scalar-sized and are added after the kernel reports its thread count.
        kernel_scratch_bytes = 2 * n * 8
    else:
        kernel_scratch_bytes = 2 * n * 8 + 3 * 8
    caller_vector_bytes = n * (x_dim + y_dim) * 8
    return {
        "distance_matrix_allocated": False,
        "distance_matrix_slots": 0,
        "kernel_scratch_bytes": kernel_scratch_bytes,
        "caller_vector_bytes": caller_vector_bytes,
        "n_squared_float64_bytes": n_squared_bytes,
        "kernel_scratch_ratio_to_n_squared": kernel_scratch_bytes / n_squared_bytes,
        "workspace_slot_ratio_to_n_squared": (2 * n) / max(1, n * n),
        "all_accounted_workspace_ratio_to_n_squared": (
            (kernel_scratch_bytes + caller_vector_bytes) / n_squared_bytes
        ),
        "threshold_ratio": 0.25,
    }


def _result_from_stats(
    pair: NormalizedPair,
    stats: dict[str, Any],
    workspace: dict[str, Any],
) -> DistanceCorrelationResult:
    n = len(pair.x)
    identity = DimensionIdentity(pair.x_dimension, pair.y_dimension)
    status_code = int(stats.get("status_code", 0))
    cross = float(stats["cross_sum"])
    xx = float(stats["x_self_sum"])
    yy = float(stats["y_self_sum"])

    if n == 0:
        status = STATUS_EMPTY
        estimable = False
        value = 0.0
        squared = 0.0
        dependence_state = "not_estimable"
        zero_dependence = True
    elif n == 1 or status_code == 3:
        status = STATUS_ONE_SAMPLE
        estimable = False
        value = 0.0
        squared = 0.0
        dependence_state = "not_estimable"
        zero_dependence = True
    elif status_code in (4, 5) or xx <= 0.0 or yy <= 0.0:
        status = STATUS_X_CONSTANT if xx <= yy else STATUS_Y_CONSTANT
        estimable = False
        value = 0.0
        squared = 0.0
        dependence_state = "not_estimable"
        zero_dependence = True
    else:
        squared = float(stats["squared"])
        value = float(stats["value"])
        if not math.isfinite(value) or not math.isfinite(squared):
            raise DcorValidationError("distance correlation produced a non-finite result")
        if squared < 0.0 and squared > -1e-12:
            squared = 0.0
        if squared > 1.0 and squared < 1.0 + 1e-12:
            squared = 1.0
        value = math.sqrt(max(0.0, min(1.0, squared)))
        status = STATUS_OK
        estimable = True
        zero_dependence = value <= ZERO_TOLERANCE
        dependence_state = "zero" if zero_dependence else "dependent"

    statistics = {
        "cross_centered_sum": cross,
        "x_centered_self_sum": xx,
        "y_centered_self_sum": yy,
        "distance_covariance_squared_sum": cross / (n * n) if n else 0.0,
        "x_distance_variance_squared_sum": xx / (n * n) if n else 0.0,
        "y_distance_variance_squared_sum": yy / (n * n) if n else 0.0,
        "ordered_pair_scans": int(stats.get("ordered_pairs", n * n)),
        "unordered_sample_pairs": int(stats.get("unordered_pairs", n * (n - 1) // 2)),
        "threads": int(stats.get("threads", 1)),
        "native_error": stats.get("error", ""),
    }
    actual_threads = int(statistics["threads"])
    reduction_bytes = 6 * max(1, actual_threads) * 16
    workspace["kernel_scratch_bytes"] = int(workspace.get("kernel_scratch_bytes", 2 * n * 8)) + reduction_bytes
    workspace["kernel_scratch_ratio_to_n_squared"] = (
        workspace["kernel_scratch_bytes"] / max(1, n * n * 8)
    )
    workspace["workspace_slot_ratio_to_n_squared"] = (
        2 * n + 6 * max(1, actual_threads)
    ) / max(1, n * n)
    workspace["threshold_ratio"] = 0.25
    return DistanceCorrelationResult(
        distance_correlation=value,
        distance_correlation_squared=squared,
        valid_sample_count=n,
        dimension_identity=identity,
        status=status,
        zero_dependence=zero_dependence,
        dependence_state=dependence_state,
        estimable=estimable,
        first_inconsistent_sample=None,
        statistics=statistics,
        workspace=workspace,
        backend=str(stats.get("backend", "unknown")),
    )


def compute_distance_correlation(
    x: Any,
    y: Any,
    *,
    sample_ids: Optional[Sequence[Any]] = None,
    x_dimension: Optional[int] = None,
    y_dimension: Optional[int] = None,
    threads: int = 0,
    backend: str = "auto",
) -> DistanceCorrelationResult:
    """Compute the standard biased distance correlation between paired rows.

    ``x`` and ``y`` are sample-by-feature matrices.  Their feature dimensions
    may differ.  Row order is arbitrary because all pairwise distances and
    the resulting statistic are permutation invariant.
    """
    pair = normalize_pair(
        x,
        y,
        x_dimension=x_dimension,
        y_dimension=y_dimension,
        sample_ids=sample_ids,
    )
    n = len(pair.x)
    workspace = _workspace_report(n, pair.x_dimension, pair.y_dimension, "cpp")

    if n <= 1:
        stats = {
            "status_code": 2 if n == 0 else 3,
            "cross_sum": 0.0,
            "x_self_sum": 0.0,
            "y_self_sum": 0.0,
            "ordered_pairs": n * n,
            "unordered_pairs": 0,
            "threads": 1,
            "backend": "edge-contract",
        }
        workspace["backend_selected"] = "edge-contract"
        return _result_from_stats(pair, stats, workspace)

    use_native = backend in ("auto", "native", "cpp")
    if use_native:
        try:
            x_flat = _flatten(pair.x)
            y_flat = _flatten(pair.y)
            stats = compute_native(
                x_flat,
                n,
                pair.x_dimension,
                y_flat,
                pair.y_dimension,
                threads=threads,
            )
            workspace["backend_selected"] = stats["backend"]
            result = _result_from_stats(pair, stats, workspace)
            workspace["kernel_scratch_ratio_to_n_squared"] = (
                result.workspace["kernel_scratch_ratio_to_n_squared"]
            )
            return result
        except (NativeBuildError, OSError, ImportError) as exc:
            if backend == "native":
                raise DcorValidationError(f"native backend unavailable: {exc}") from exc
            stats = compute_python_kernel(pair)
            workspace["backend_selected"] = stats["backend"]
    else:
        stats = compute_python_kernel(pair)
        workspace["backend_selected"] = stats["backend"]

    workspace = _workspace_report(n, pair.x_dimension, pair.y_dimension, "python")
    workspace["backend_selected"] = stats["backend"]
    return _result_from_stats(pair, stats, workspace)


def distance_correlation(x: Any, y: Any, **kwargs: Any) -> float:
    """Convenience function returning only the canonical R value."""
    return compute_distance_correlation(x, y, **kwargs).distance_correlation
