"""Pure-Python fallback for the same E-step contract."""

from __future__ import annotations

import math
import time
from typing import Sequence

from ._types import (
    ComponentSpec,
    ComponentState,
    ComponentStats,
    EStepResult,
    Metrics,
    ResponsibilityMatrix,
)

_LOG_TWO_PI = 1.837877066409345483560659472811235279


def _cholesky(covariance: list[float], dim: int, floor: float) -> list[float]:
    matrix = list(covariance)
    scale = floor
    for axis in range(dim):
        scale = max(scale, abs(matrix[axis * dim + axis]) * 1e-18)
    min_diag = max(floor, scale)
    for _attempt in range(12):
        lower = [0.0] * (dim * dim)
        okay = True
        for row in range(dim):
            for col in range(row + 1):
                value = matrix[row * dim + col]
                for inner in range(col):
                    value -= lower[row * dim + inner] * lower[col * dim + inner]
                if row == col:
                    if not (value > 0.0) or not math.isfinite(value):
                        okay = False
                        break
                    lower[row * dim + col] = math.sqrt(value)
                else:
                    if not (lower[col * dim + col] > 0.0):
                        okay = False
                        break
                    lower[row * dim + col] = value / lower[col * dim + col]
            if not okay:
                break
        if okay:
            return lower
        for axis in range(dim):
            matrix[axis * dim + axis] += min_diag
    raise ValueError("covariance is not positive definite")


def _log_density(
    component: ComponentSpec,
    lower: list[float],
    log_norm: float,
    x: Sequence[float],
    dim: int,
) -> float:
    if component.weight <= 0.0:
        return -math.inf
    work = [0.0] * dim
    quadratic = 0.0
    for row in range(dim):
        value = x[row] - component.mean[row]
        for col in range(row):
            value -= lower[row * dim + col] * work[col]
        diagonal = lower[row * dim + row]
        work[row] = value / diagonal
        quadratic += work[row] * work[row]
    return log_norm - 0.5 * quadratic


def e_step(
    components: list[ComponentSpec],
    sample_vectors: Sequence[Sequence[float]],
    sample_ids: list[str],
    dim: int,
    covariance_floor: float,
) -> EStepResult:
    started = time.perf_counter()
    n = len(sample_vectors)
    k = len(components)
    try:
        lower_triangles = [_cholesky(component.covariance, dim, covariance_floor) for component in components]
    except ValueError as exc:
        raise ValueError(f"{exc}; component identity and covariance were checked exactly") from exc

    log_norms: list[float] = []
    for component, lower in zip(components, lower_triangles):
        if component.weight <= 0.0:
            log_norms.append(-math.inf)
            continue
        log_det = 0.0
        for axis in range(dim):
            log_det += 2.0 * math.log(lower[axis * dim + axis])
        log_norms.append(math.log(component.weight) - 0.5 * (dim * _LOG_TWO_PI + log_det))

    responsibilities: list[float] = []
    assignments: list[int] = []
    stats_n = [0.0] * k
    stats_sum_x = [[0.0] * dim for _ in range(k)]
    stats_sum_xx = [[0.0] * (dim * dim) for _ in range(k)]
    log_likelihood = 0.0
    responsibility_mass = 0.0

    for x in sample_vectors:
        log_densities = [
            _log_density(component, lower, log_norm, x, dim)
            for component, lower, log_norm in zip(components, lower_triangles, log_norms)
        ]
        maximum = max(log_densities)
        if not math.isfinite(maximum):
            raise ValueError("no finite component density for a sample")
        exponentials = [
            math.exp(value - maximum) if math.isfinite(value) else 0.0
            for value in log_densities
        ]
        denominator = math.fsum(exponentials)
        if not (denominator > 0.0):
            raise ValueError("responsibility denominator is zero")
        normalized = [value / denominator for value in exponentials]
        log_likelihood += maximum + math.log(denominator)
        best = 0
        best_value = -1.0
        for index, value in enumerate(normalized):
            responsibilities.append(value)
            responsibility_mass += value
            stats_n[index] += value
            for axis in range(dim):
                stats_sum_x[index][axis] += value * x[axis]
            for row in range(dim):
                weighted = value * x[row]
                for col in range(row + 1):
                    stats_sum_xx[index][row * dim + col] += weighted * x[col]
            if value > best_value or (
                value == best_value and components[index].id < components[best].id
            ):
                best = index
                best_value = value
        assignments.append(best)

    states: list[ComponentState] = []
    for index, component in enumerate(components):
        upper = stats_sum_xx[index]
        full = [0.0] * (dim * dim)
        for row in range(dim):
            for col in range(row + 1):
                full[row * dim + col] = upper[row * dim + col]
                full[col * dim + row] = upper[row * dim + col]
        states.append(
            ComponentState(
                id=component.id,
                weight=component.weight,
                mean=list(component.mean),
                covariance=list(component.covariance),
                stats=ComponentStats(stats_n[index], stats_sum_x[index], full),
                empty=not (stats_n[index] > 0.0),
            )
        )

    elapsed = max(time.perf_counter() - started, 0.0)
    responsibility_bytes = n * k * 8
    scratch_bytes = k * 8 * 2 + dim * 8
    metrics = Metrics(
        sample_count=n,
        component_count=k,
        pair_count=n * k,
        responsibility_bytes=responsibility_bytes,
        scratch_bytes=scratch_bytes,
        scratch_ratio=scratch_bytes / responsibility_bytes if responsibility_bytes else 0.0,
        elapsed_seconds=elapsed,
        pairs_per_second=(n * k / elapsed) if elapsed > 0.0 else 0.0,
        responsibility_mass=responsibility_mass,
    )
    return EStepResult(
        sample_ids=list(sample_ids),
        component_ids=[component.id for component in components],
        responsibilities=ResponsibilityMatrix(responsibilities, n, k),
        assignments=assignments,
        components=states,
        log_likelihood=log_likelihood,
        metrics=metrics,
        dim=dim,
        backend="python",
    )
