"""High-precision reference used by differential tests and acceptance."""

from __future__ import annotations

from typing import Any

import numpy as np

from .numerics import as_square_matrix, backward_from_decomposition, symmetrize


def _mpmath():
    try:
        import mpmath as mp
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("mpmath is required for high-precision references") from exc
    return mp


def high_precision_inverse_sqrt(
    matrix: Any,
    *,
    dps: int = 100,
) -> dict[str, Any]:
    """Return transform, eigenvalues, and gradient at arbitrary precision."""

    mp = _mpmath()
    a_float = as_square_matrix(matrix)
    a_symmetric, _, _ = symmetrize(a_float)
    with mp.workdps(dps):
        a = mp.matrix([[mp.mpf(float(value)) for value in row] for row in a_symmetric])
        eigenvalues, eigenvectors = mp.eigsy(a)
        values = [eigenvalues[i] for i in range(a.rows)]
        vectors = [[eigenvectors[i, j] for j in range(a.cols)] for i in range(a.rows)]
        weights = [mp.power(value, mp.mpf("-0.5")) if value > 0 else mp.mpf("nan") for value in values]
        y = mp.matrix(a.rows, a.cols)
        for i in range(a.rows):
            for j in range(a.cols):
                total = mp.mpf(0)
                for k in range(a.rows):
                    total += vectors[i][k] * weights[k] * vectors[j][k]
                y[i, j] = total
        residual = y * a * y - mp.eye(a.rows)
        reconstruction_error = max(abs(residual[i, j]) for i in range(a.rows) for j in range(a.cols))
        value_array = np.array([float(value) for value in values], dtype=np.float64)
        vector_array = np.array(vectors, dtype=np.float64)
        y_array = np.array([[float(y[i, j]) for j in range(a.cols)] for i in range(a.rows)], dtype=np.float64)
        gradient_float = backward_from_decomposition(
            value_array,
            vector_array,
            y_array,
            positive_mask=value_array > 0,
            default_to_transform=y_array,
        )
    return {
        "transform": y_array,
        "eigenvalues": value_array,
        "eigenvectors": vector_array,
        "gradient": gradient_float,
        "reconstruction_error": float(reconstruction_error),
        "dps": dps,
    }


def high_precision_solve(
    matrix: Any,
    *,
    upstream: Any = None,
    policy: str = "strict",
    floor: float | None = None,
    dps: int = 100,
) -> dict[str, Any]:
    """Full transform path at arbitrary precision, including backward."""

    mp = _mpmath()
    a_float = as_square_matrix(matrix)
    a_symmetric, asymmetry, asymmetry_relative = symmetrize(a_float)
    with mp.workdps(dps):
        a = mp.matrix([[mp.mpf(float(value)) for value in row] for row in a_symmetric])
        eigenvalues, eigenvectors = mp.eigsy(a)
        count = a.rows
        values = [eigenvalues[i] for i in range(count)]
        vectors = [[eigenvectors[i, j] for j in range(count)] for i in range(count)]
        scale = max(abs(value) for value in values) if values else mp.mpf(0)
        negative_tolerance = 64 * mp.eps * max(scale, mp.mpf("1e-300"))
        positive = [value > 0 for value in values]
        negative = [value < -negative_tolerance for value in values]
        zero = [not positive[i] and not negative[i] for i in range(count)]
        positive_values = [values[i] for i in range(count) if positive[i]]
        condition = (
            max(positive_values) / min(positive_values)
            if positive_values
            else mp.mpf("inf")
        )
        weights = [mp.mpf(0)] * count
        for i in range(count):
            if positive[i]:
                weights[i] = mp.power(values[i], mp.mpf("-0.5"))
        if not positive:
            state = "non_positive_definite"
        elif any(negative):
            state = "indefinite"
        elif any(zero):
            state = "singular"
        else:
            state = "spd"
        usable = state == "spd"
        if state != "spd" and policy in ("pseudo", "pinv", "pseudoinverse"):
            usable = not any(negative) and bool(positive)
        elif state != "spd" and policy in ("clamp", "regularize", "regularized", "floor"):
            usable = True
            if floor is None:
                floor_mp = max(scale * 16 * mp.eps, mp.mpf("1e-300"))
            else:
                floor_mp = mp.mpf(float(floor))
            for i in range(count):
                if not positive[i]:
                    weights[i] = mp.power(floor_mp, mp.mpf("-0.5"))
        y = mp.matrix(count, count)
        for i in range(count):
            for j in range(count):
                total = mp.mpf(0)
                for k in range(count):
                    total += vectors[i][k] * weights[k] * vectors[j][k]
                y[i, j] = total
        residual = y * a * y - mp.eye(count)
        reconstruction_error = max(
            (abs(residual[i, j]) for i in range(count) for j in range(count)),
            default=mp.mpf(0),
        )
        if all(weight != 0 for weight in weights):
            inverse_y = mp.inverse(y)
            reconstruction = a - inverse_y * inverse_y
        else:
            reconstruction = residual.copy()
        if upstream is None:
            upstream_matrix = y
        else:
            upstream_float = as_square_matrix(upstream, name="upstream")
            upstream_matrix = mp.matrix(
                [[mp.mpf(float(upstream_float[i, j])) for j in range(count)] for i in range(count)]
            )
        h = eigenvectors.T * (upstream_matrix + upstream_matrix.T) * mp.mpf("0.5") * eigenvectors
        spectral = mp.matrix(count, count)
        for i in range(count):
            for j in range(count):
                if i == j:
                    if positive[i]:
                        spectral[i, j] = h[i, j] * (-mp.mpf("0.5")) * mp.power(values[i], mp.mpf("-1.5"))
                    continue
                if not (positive[i] and positive[j]):
                    continue
                delta = values[i] - values[j]
                midpoint = (values[i] + values[j]) * mp.mpf("0.5")
                if abs(delta) <= 64 * mp.eps * max(abs(midpoint), mp.mpf("1e-300")):
                    quotient = -mp.mpf("0.5") * mp.power(midpoint, mp.mpf("-1.5"))
                else:
                    quotient = (weights[i] - weights[j]) / delta
                spectral[i, j] = h[i, j] * quotient
        gradient = eigenvectors * spectral * eigenvectors.T
        gradient = (gradient + gradient.T) * mp.mpf("0.5")
        y_array = np.array([[float(y[i, j]) for j in range(count)] for i in range(count)], dtype=np.float64)
        vector_array = np.array(vectors, dtype=np.float64)
        value_array = np.array([float(value) for value in values], dtype=np.float64)
        gradient_array = np.array(
            [[float(gradient[i, j]) for j in range(count)] for i in range(count)],
            dtype=np.float64,
        )
        residual_array = np.array(
            [[float(residual[i, j]) for j in range(count)] for i in range(count)],
            dtype=np.float64,
        )
        reconstruction_array = np.array(
            [[float(reconstruction[i, j]) for j in range(count)] for i in range(count)],
            dtype=np.float64,
        )
    return {
        "transform": y_array,
        "eigenvalues": value_array,
        "eigenvectors": vector_array,
        "gradient": gradient_array,
        "residual": residual_array,
        "reconstruction": reconstruction_array,
        "reconstruction_error": float(reconstruction_error),
        "condition_number": float(condition),
        "state": state,
        "usable": usable,
        "positive_count": sum(positive),
        "negative_count": sum(negative),
        "zero_count": sum(zero),
        "min_positive": float(min(positive_values)) if positive_values else float("nan"),
        "scale": float(scale),
        "asymmetry": asymmetry,
        "asymmetry_relative": asymmetry_relative,
        "dps": dps,
    }


def scaled_max_error(got: Any, expected: Any, *, scale: float | None = None) -> float:
    got_array = np.asarray(got, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)
    difference = np.abs(got_array - expected_array)
    if scale is None:
        denominator = max(1.0, float(np.max(np.abs(expected_array))) if expected_array.size else 1.0)
    else:
        denominator = max(float(scale), np.finfo(np.float64).tiny)
    return float(np.max(difference) / denominator) if difference.size else 0.0


def compare_to_reference(
    matrix: Any,
    result: Any,
    *,
    dps: int = 100,
    scale: float | None = None,
) -> dict[str, float]:
    reference = high_precision_inverse_sqrt(matrix, dps=dps)
    transform = getattr(result, "transform", result)
    gradient = getattr(result, "gradient", None)
    payload = {
        "transform_scaled_max_error": scaled_max_error(transform, reference["transform"], scale=scale),
        "eigenvalue_scaled_max_error": scaled_max_error(
            getattr(result, "eigenvalues", reference["eigenvalues"]),
            reference["eigenvalues"],
            scale=scale,
        ),
    }
    if gradient is not None:
        payload["gradient_scaled_max_error"] = scaled_max_error(gradient, reference["gradient"], scale=scale)
    return payload


decimal_inverse_sqrt = high_precision_inverse_sqrt
mp_inverse_sqrt = high_precision_inverse_sqrt

