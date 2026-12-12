"""Independent high-precision reference for tests and acceptance checks."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any, Sequence

from ._inputs import normalize_components, normalize_samples

_PI = Decimal(
    "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899"
)


def _decimal(value: Any) -> Decimal:
    return Decimal(str(float(value)))


def _cholesky(covariance: Sequence[Decimal], dim: int, floor: Decimal) -> list[Decimal]:
    matrix = list(covariance)
    scale = floor
    for axis in range(dim):
        scale = max(scale, abs(matrix[axis * dim + axis]) * Decimal("1e-18"))
    min_diag = max(floor, scale)
    for _attempt in range(16):
        lower = [Decimal(0)] * (dim * dim)
        okay = True
        for row in range(dim):
            for col in range(row + 1):
                value = matrix[row * dim + col]
                for inner in range(col):
                    value -= lower[row * dim + inner] * lower[col * dim + inner]
                if row == col:
                    if value <= 0:
                        okay = False
                        break
                    lower[row * dim + col] = value.sqrt()
                else:
                    lower[row * dim + col] = value / lower[col * dim + col]
            if not okay:
                break
        if okay:
            return lower
        for axis in range(dim):
            matrix[axis * dim + axis] += min_diag
    raise ValueError("reference covariance is not positive definite")


def decimal_responsibilities(
    samples: Sequence[Any],
    components: Sequence[Any],
    *,
    sample_ids: Sequence[str] | None = None,
    covariance_floor: float = 1e-300,
    precision: int = 80,
) -> dict[str, Any]:
    specs, dim = normalize_components(components)
    _vectors, _flat, ids = normalize_samples(samples, dim, sample_ids)
    floor = _decimal(covariance_floor)
    with localcontext() as context:
        context.prec = precision
        context.Emax = 10**9
        context.Emin = -(10**9)
        lower_triangles = [
            _cholesky(
                [_decimal(value) for value in component.covariance],
                dim,
                floor,
            )
            for component in specs
        ]
        log_norms: list[Decimal] = []
        for component, lower in zip(specs, lower_triangles):
            weight = _decimal(component.weight)
            if weight <= 0:
                log_norms.append(Decimal("-Infinity"))
                continue
            log_det = Decimal(0)
            for axis in range(dim):
                log_det += Decimal(2) * lower[axis * dim + axis].ln()
            log_norm = weight.ln() - Decimal(0.5) * (
                Decimal(dim) * (Decimal(2) * _PI).ln() + log_det
            )
            log_norms.append(log_norm)

        all_responsibilities: list[list[Decimal]] = []
        assignments: list[int] = []
        stats_n = [Decimal(0)] * len(specs)
        stats_sum_x = [[Decimal(0)] * dim for _ in specs]
        stats_sum_xx = [[Decimal(0)] * (dim * dim) for _ in specs]
        log_likelihood = Decimal(0)
        for x in _vectors:
            densities: list[Decimal] = []
            for component, lower, log_norm in zip(specs, lower_triangles, log_norms):
                if component.weight <= 0:
                    densities.append(Decimal("-Infinity"))
                    continue
                work = [Decimal(0)] * dim
                quadratic = Decimal(0)
                for row in range(dim):
                    value = _decimal(x[row]) - _decimal(component.mean[row])
                    for col in range(row):
                        value -= lower[row * dim + col] * work[col]
                    work[row] = value / lower[row * dim + row]
                    quadratic += work[row] * work[row]
                densities.append(log_norm - Decimal(0.5) * quadratic)
            maximum = max(densities)
            if not maximum.is_finite():
                raise ValueError("no finite reference density")
            exponentials = [
                (density - maximum).exp() if density.is_finite() else Decimal(0)
                for density in densities
            ]
            denominator = sum(exponentials, Decimal(0))
            row = [value / denominator for value in exponentials]
            all_responsibilities.append(row)
            log_likelihood += maximum + denominator.ln()
            best = min(
                range(len(specs)),
                key=lambda index: (-row[index], specs[index].id),
            )
            assignments.append(best)
            for index, value in enumerate(row):
                stats_n[index] += value
                for axis in range(dim):
                    stats_sum_x[index][axis] += value * _decimal(x[axis])
                for first in range(dim):
                    weighted = value * _decimal(x[first])
                    for second in range(first + 1):
                        stats_sum_xx[index][first * dim + second] += (
                            weighted * _decimal(x[second])
                        )

        return {
            "sample_ids": list(ids),
            "component_ids": [component.id for component in specs],
            "responsibilities": [
                [float(value) for value in row] for row in all_responsibilities
            ],
            "assignments": assignments,
            "stats_n": [float(value) for value in stats_n],
            "stats_sum_x": [
                [float(value) for value in row] for row in stats_sum_x
            ],
            "stats_sum_xx": [
                [
                    float(
                        stats_sum_xx[component][row * dim + col]
                        if row >= col
                        else stats_sum_xx[component][col * dim + row]
                    )
                    for row in range(dim)
                    for col in range(dim)
                ]
                for component in range(len(specs))
            ],
            "log_likelihood": float(log_likelihood),
        }
