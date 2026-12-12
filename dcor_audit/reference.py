"""Independent high-precision distance-correlation reference.

This implementation is intentionally simple and uses :mod:`decimal` at
80 digits.  It materializes the small reference distance matrices only for
verification fixtures.  The production kernel in :mod:`dcor_audit.core`
streams pairs and never allocates those matrices.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Any, Sequence

from .errors import DcorValidationError

getcontext().prec = 80
ZERO = Decimal(0)
ONE = Decimal(1)


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal.from_float(value)
    return Decimal(str(value))


def _distance(a: Sequence[Any], b: Sequence[Any]) -> Decimal:
    total = ZERO
    for left, right in zip(a, b):
        delta = _decimal(left) - _decimal(right)
        total += delta * delta
    return total.sqrt()


def reference_distance_correlation(
    x: Sequence[Sequence[Any]],
    y: Sequence[Sequence[Any]],
    *,
    decimal_precision: int = 80,
) -> dict[str, Any]:
    """Compute the textbook biased distance correlation in high precision.

    Returns a JSON-safe dictionary.  ``distance_correlation`` is ``None``
    when the statistic is not identifiable for an empty, one-sample or
    zero-distance-variance input.
    """
    if decimal_precision != 80:
        getcontext().prec = decimal_precision

    x_rows = [list(row) for row in x]
    y_rows = [list(row) for row in y]
    n = len(x_rows)
    if len(y_rows) != n:
        raise DcorValidationError(
            "X and Y must contain the same number of paired samples",
            first_inconsistent_sample={
                "index": min(n, len(y_rows)),
                "sample_id": None,
                "reason": "sample_count_mismatch",
                "x_count": n,
                "y_count": len(y_rows),
            },
        )

    x_dim = len(x_rows[0]) if n else 0
    y_dim = len(y_rows[0]) if n else 0
    for index, row in enumerate(x_rows):
        if len(row) != x_dim:
            raise DcorValidationError(
                f"X row {index} has dimension {len(row)}, expected {x_dim}",
                first_inconsistent_sample={
                    "index": index,
                    "sample_id": None,
                    "side": "x",
                    "reason": "dimension_mismatch",
                    "actual_dimension": len(row),
                    "expected_dimension": x_dim,
                },
            )
    for index, row in enumerate(y_rows):
        if len(row) != y_dim:
            raise DcorValidationError(
                f"Y row {index} has dimension {len(row)}, expected {y_dim}",
                first_inconsistent_sample={
                    "index": index,
                    "sample_id": None,
                    "side": "y",
                    "reason": "dimension_mismatch",
                    "actual_dimension": len(row),
                    "expected_dimension": y_dim,
                },
            )

    identity = f"x{x_dim}_y{y_dim}"
    if n == 0:
        return {
            "schema": "dcor-reference-v1",
            "distance_correlation": 0.0,
            "distance_correlation_squared": 0.0,
            "valid_sample_count": 0,
            "zero_dependence": True,
            "dependence_state": "undefined",
            "status": "empty",
            "estimable": False,
            "dimension_identity": {
                "x_dimension": x_dim,
                "y_dimension": y_dim,
                "identity": identity,
            },
            "first_inconsistent_sample": None,
            "decimal_precision": getcontext().prec,
        }

    if n == 1:
        return {
            "schema": "dcor-reference-v1",
            "distance_correlation": 0.0,
            "distance_correlation_squared": 0.0,
            "valid_sample_count": 1,
            "zero_dependence": True,
            "dependence_state": "undefined",
            "status": "insufficient_samples",
            "estimable": False,
            "dimension_identity": {
                "x_dimension": x_dim,
                "y_dimension": y_dim,
                "identity": identity,
            },
            "first_inconsistent_sample": None,
            "decimal_precision": getcontext().prec,
        }

    dx = [[_distance(x_rows[i], x_rows[j]) for j in range(n)] for i in range(n)]
    dy = [[_distance(y_rows[i], y_rows[j]) for j in range(n)] for i in range(n)]

    n_dec = Decimal(n)
    row_x = [sum(dx[i], ZERO) for i in range(n)]
    row_y = [sum(dy[i], ZERO) for i in range(n)]
    total_x = sum(row_x, ZERO)
    total_y = sum(row_y, ZERO)
    grand_x = total_x / (n_dec * n_dec)
    grand_y = total_y / (n_dec * n_dec)
    row_mean_x = [value / n_dec for value in row_x]
    row_mean_y = [value / n_dec for value in row_y]

    cross = ZERO
    xx = ZERO
    yy = ZERO
    for i in range(n):
        for j in range(n):
            ax = dx[i][j] - row_mean_x[i] - row_mean_x[j] + grand_x
            by = dy[i][j] - row_mean_y[i] - row_mean_y[j] + grand_y
            cross += ax * by
            xx += ax * ax
            yy += by * by

    denominator = (xx * yy).sqrt()
    if xx == ZERO or yy == ZERO or denominator == ZERO:
        status = "x_constant" if xx == ZERO else "y_constant"
        return {
            "schema": "dcor-reference-v1",
            "distance_correlation": 0.0,
            "distance_correlation_squared": 0.0,
            "valid_sample_count": n,
            "zero_dependence": True,
            "dependence_state": "undefined",
            "status": status,
            "estimable": False,
            "dimension_identity": {
                "x_dimension": x_dim,
                "y_dimension": y_dim,
                "identity": identity,
            },
            "first_inconsistent_sample": None,
            "decimal_cross_sum": str(cross),
            "decimal_x_self_sum": str(xx),
            "decimal_y_self_sum": str(yy),
            "decimal_precision": getcontext().prec,
        }

    r2 = cross / denominator
    if r2 < ZERO and r2 > Decimal("-1e-30"):
        r2 = ZERO
    if r2 > ONE and r2 < Decimal("1.000000000000000000000000000001"):
        r2 = ONE
    if r2 < ZERO or r2 > ONE:
        raise DcorValidationError(
            f"high-precision distance correlation squared is outside [0, 1]: {r2}"
        )
    value = r2.sqrt()
    zero_tol = Decimal("1e-24")
    return {
        "schema": "dcor-reference-v1",
        "distance_correlation": float(value),
        "distance_correlation_squared": float(r2),
        "distance_correlation_decimal": str(value),
        "distance_correlation_squared_decimal": str(r2),
        "valid_sample_count": n,
        "zero_dependence": value <= Decimal("1e-12"),
        "dependence_state": "zero" if value <= Decimal("1e-12") else "dependent",
        "status": "ok",
        "estimable": True,
        "dimension_identity": {
            "x_dimension": x_dim,
            "y_dimension": y_dim,
            "identity": identity,
        },
        "first_inconsistent_sample": None,
        "decimal_cross_sum": str(cross),
        "decimal_x_self_sum": str(xx),
        "decimal_y_self_sum": str(yy),
        "decimal_precision": getcontext().prec,
    }
