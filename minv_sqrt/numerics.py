"""Numerical primitives for symmetric inverse square roots."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from .errors import MisqrtError, NonPositiveDefiniteError
from .types import DomainState, ErrorMetric, Matrix, Policy

_EPS = float(np.finfo(np.float64).eps)
_TINY = float(np.finfo(np.float64).tiny)


def as_square_matrix(value: Any, *, name: str = "matrix") -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        side = int(round(math.sqrt(array.size)))
        if side * side != array.size:
            raise MisqrtError(f"{name} must be square or a square flattened array")
        array = array.reshape(side, side)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise MisqrtError(f"{name} must be a square two-dimensional matrix")
    if not np.all(np.isfinite(array)):
        raise MisqrtError(f"{name} contains non-finite values")
    return np.array(array, dtype=np.float64, order="C", copy=True)


def symmetrize(array: np.ndarray) -> tuple[np.ndarray, float, float]:
    raw = np.asarray(array, dtype=np.float64)
    difference = raw - raw.T
    max_abs = float(np.max(np.abs(difference))) if raw.size else 0.0
    norm = float(np.linalg.norm(raw))
    relative = max_abs / norm if norm > 0.0 else 0.0
    if max_abs == 0.0:
        return np.array(raw, dtype=np.float64, order="C", copy=True), 0.0, 0.0
    symmetric = 0.5 * (raw + raw.T)
    return np.ascontiguousarray(symmetric), max_abs, relative


def normalize_policy(policy: Any) -> Policy:
    if isinstance(policy, Policy):
        return policy
    text = str(policy or "strict").strip().lower().replace("-", "_")
    aliases = {
        "error": Policy.RAISE,
        "reject": Policy.RAISE,
        "fail": Policy.RAISE,
        "diagnostic": Policy.REPORT,
        "none": Policy.STRICT,
        "floor": Policy.CLAMP,
        "clamped": Policy.CLAMP,
        "regularized": Policy.REGULARIZE,
        "project": Policy.CLAMP,
        "projected": Policy.CLAMP,
        "pinv": Policy.PSEUDO,
        "pseudoinverse": Policy.PSEUDO,
    }
    if text in aliases:
        return aliases[text]
    try:
        return Policy(text)
    except ValueError as exc:
        raise MisqrtError(f"unknown non-positive policy {policy!r}") from exc


def decompose_symmetric(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ascending eigenvalues, orthonormal columns, and off-diagonal norm."""

    symmetric = np.asarray(array, dtype=np.float64)
    values, vectors = np.linalg.eigh(symmetric, UPLO="L")
    off_diagonal = symmetric - np.diag(np.diag(symmetric))
    off_norm = float(np.linalg.norm(off_diagonal))
    return np.asarray(values, dtype=np.float64), np.asarray(vectors, dtype=np.float64), off_norm


def classify_eigenvalues(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "state": DomainState.INVALID,
            "positive": np.zeros(0, dtype=bool),
            "negative": np.zeros(0, dtype=bool),
            "zero": np.zeros(0, dtype=bool),
            "positive_count": 0,
            "negative_count": 0,
            "zero_count": 0,
            "scale": 0.0,
            "negative_tolerance": 0.0,
            "condition_number": float("inf"),
            "min_positive": float("nan"),
        }
    scale = float(np.max(np.abs(values)))
    negative_tolerance = 64.0 * _EPS * max(scale, _TINY)
    positive = values > 0.0
    negative = values < -negative_tolerance
    zero = ~positive & ~negative
    positive_count = int(np.count_nonzero(positive))
    negative_count = int(np.count_nonzero(negative))
    zero_count = int(np.count_nonzero(zero))
    if negative_count:
        state = DomainState.INDEFINITE if positive_count else DomainState.NON_POSITIVE_DEFINITE
    elif zero_count:
        state = DomainState.SINGULAR
    else:
        state = DomainState.SPD
    positive_values = values[positive]
    min_positive = float(np.min(positive_values)) if positive_values.size else float("nan")
    max_positive = float(np.max(positive_values)) if positive_values.size else float("nan")
    condition = max_positive / min_positive if positive_values.size else float("inf")
    return {
        "state": state,
        "positive": positive,
        "negative": negative,
        "zero": zero,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "zero_count": zero_count,
        "scale": scale,
        "negative_tolerance": negative_tolerance,
        "condition_number": float(condition),
        "min_positive": min_positive,
    }


def inverse_sqrt_weights(
    values: np.ndarray,
    classes: dict[str, Any],
    policy: Policy,
    *,
    floor: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Return spectral weights without truncating any positive eigenvalue."""

    values = np.asarray(values, dtype=np.float64)
    weights = np.zeros_like(values)
    positive = classes["positive"]
    if np.any(positive):
        weights[positive] = 1.0 / np.sqrt(values[positive])
    needs_floor = classes["negative_count"] > 0 or classes["zero_count"] > 0
    usable = bool(np.any(positive))
    if not needs_floor:
        return weights, True
    if policy is Policy.STRICT or policy is Policy.REPORT:
        return weights, False
    if policy is Policy.RAISE:
        return weights, False
    if policy is Policy.PSEUDO:
        if classes["negative_count"] > 0:
            return weights, False
        return weights, usable
    if policy in (Policy.CLAMP, Policy.REGULARIZE):
        scale = float(classes["scale"])
        if not math.isfinite(scale) or scale <= 0.0:
            scale = _TINY
        if floor is None:
            floor = max(scale * (16.0 * _EPS), _TINY)
        floor = float(max(floor, _TINY))
        replace = ~positive
        weights[replace] = 1.0 / math.sqrt(floor)
        return weights, True
    return weights, False


def build_transform(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    result = (vectors * weights[np.newaxis, :]) @ vectors.T
    return 0.5 * (result + result.T)


def metrics_for_residual(residual: np.ndarray, scale: float) -> ErrorMetric:
    absolute = np.asarray(residual, dtype=np.float64)
    max_abs = float(np.max(np.abs(absolute))) if absolute.size else 0.0
    fro = float(np.linalg.norm(absolute))
    denom = max(1.0, float(scale))
    relative = fro / denom
    return ErrorMetric(max_abs, data=absolute, max_abs=max_abs, fro=fro, relative_fro=relative)


def reconstruction_residual(a: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ErrorMetric]:
    residual = y @ a @ y
    identity = np.eye(a.shape[0], dtype=np.float64)
    residual = 0.5 * (residual + residual.T) - identity
    scale = float(np.linalg.norm(a))
    return residual, metrics_for_residual(residual, scale)


def reconstruction_from_inverse(a: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ErrorMetric]:
    inverse = np.linalg.inv(y)
    rebuilt = inverse @ inverse
    rebuilt = 0.5 * (rebuilt + rebuilt.T)
    error = rebuilt - a
    max_abs = float(np.max(np.abs(error))) if error.size else 0.0
    fro = float(np.linalg.norm(error))
    scale = max(1.0, float(np.linalg.norm(a)))
    metric = ErrorMetric(max_abs, data=error, max_abs=max_abs, fro=fro, relative_fro=fro / scale)
    return error, metric


def backward_from_decomposition(
    values: np.ndarray,
    vectors: np.ndarray,
    upstream: Any,
    *,
    positive_mask: np.ndarray | None = None,
    default_to_transform: np.ndarray | None = None,
) -> np.ndarray:
    """Frechet backward for a symmetric matrix and arbitrary upstream."""

    values = np.asarray(values, dtype=np.float64)
    q = np.asarray(vectors, dtype=np.float64)
    if upstream is None:
        if default_to_transform is None:
            raise MisqrtError("upstream gradient is required")
        upstream_array = np.asarray(default_to_transform, dtype=np.float64)
    else:
        upstream_array = np.asarray(upstream, dtype=np.float64)
    if upstream_array.shape != (values.size, values.size):
        raise MisqrtError("upstream gradient must have the same square shape")
    if positive_mask is None:
        positive_mask = values > 0.0
    positive_mask = np.asarray(positive_mask, dtype=bool)
    if not np.any(positive_mask):
        raise MisqrtError("no positive spectral direction is available")

    f = np.zeros_like(values)
    fp = np.zeros_like(values)
    active = values[positive_mask]
    f[positive_mask] = 1.0 / np.sqrt(active)
    fp[positive_mask] = -0.5 / (active * np.sqrt(active))

    h = q.T @ (0.5 * (upstream_array + upstream_array.T)) @ q
    spectral = np.empty_like(h)
    count = values.size
    for i in range(count):
        for j in range(count):
            if i == j:
                spectral[i, j] = h[i, j] * fp[i] if positive_mask[i] else 0.0
                continue
            if not (positive_mask[i] and positive_mask[j]):
                spectral[i, j] = 0.0
                continue
            delta = values[i] - values[j]
            midpoint = 0.5 * (values[i] + values[j])
            if abs(delta) <= 32.0 * _EPS * max(abs(midpoint), _TINY):
                quotient = -0.5 / (midpoint * math.sqrt(midpoint))
            else:
                quotient = (f[i] - f[j]) / delta
            spectral[i, j] = h[i, j] * quotient
    gradient = q @ spectral @ q.T
    return 0.5 * (gradient + gradient.T)


def default_backward(values: np.ndarray, vectors: np.ndarray, y: np.ndarray) -> np.ndarray:
    return backward_from_decomposition(
        values,
        vectors,
        y,
        positive_mask=values > 0.0,
        default_to_transform=y,
    )


def matrix_identity(a: np.ndarray, *, generation: Any = None) -> str:
    """Stable identity of the canonical symmetric matrix, independent of blocks."""

    symmetric = 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
    upper = np.triu(symmetric)
    canonical = np.ascontiguousarray(upper, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(str(symmetric.shape[0]).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()

