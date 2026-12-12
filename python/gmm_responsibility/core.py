"""Deterministic Gaussian-mixture responsibilities and EM updates."""

from __future__ import annotations

import math
import os
from array import array
from typing import Any, Sequence

from . import _native
from ._inputs import InputError, normalize_components, normalize_samples, normalize_shards
from ._python_kernel import e_step as python_e_step
from ._types import (
    ComponentSpec,
    ComponentState,
    ComponentStats,
    EStepResult,
    Metrics,
    ResponsibilityMatrix,
    Trajectory,
    UpdateStep,
)

DEFAULT_COVARIANCE_FLOOR = 1e-300
DEFAULT_EMPTY_WEIGHT_FLOOR = 0.0


def native_available() -> bool:
    return _native.available()


def _choose_backend(backend: str) -> str:
    backend = backend.lower()
    if backend not in {"auto", "native", "python"}:
        raise ValueError("backend must be 'auto', 'native', or 'python'")
    if backend == "native" and not _native.available():
        raise RuntimeError("native backend requested but libgmm_core.so is unavailable")
    if backend == "auto":
        return "native" if _native.available() else "python"
    return backend


def _state_from_native(
    components: list[ComponentSpec],
    payload: dict,
    dim: int,
) -> list[ComponentState]:
    k = len(components)
    states: list[ComponentState] = []
    for index, component in enumerate(components):
        sum_x = payload["stats_sum_x"][index * dim : (index + 1) * dim]
        full_xx = payload["stats_sum_xx"][index * dim * dim : (index + 1) * dim * dim]
        n = payload["stats_n"][index]
        states.append(
            ComponentState(
                id=component.id,
                weight=component.weight,
                mean=list(component.mean),
                covariance=list(component.covariance),
                stats=ComponentStats(n, list(sum_x), list(full_xx)),
                empty=not (n > 0.0),
            )
        )
    return states


def compute_responsibilities(
    samples: Sequence[Any],
    components: Sequence[Any],
    *,
    sample_ids: Sequence[str] | None = None,
    covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
    backend: str = "auto",
    normalize_weights: bool = True,
) -> EStepResult:
    """Compute exact row-normalized responsibilities for one global batch."""
    if not math.isfinite(covariance_floor) or covariance_floor < 0.0:
        raise InputError("covariance_floor must be finite and non-negative")
    specs, dim = normalize_components(components, normalize_weights=normalize_weights)
    _vectors, flat, ids = normalize_samples(samples, dim, sample_ids)
    selected = _choose_backend(backend)

    if selected == "python":
        return python_e_step(specs, list(_vectors), ids, dim, float(covariance_floor))

    payload = _native.e_step(
        flat,
        ids,
        [component.id for component in specs],
        [component.weight for component in specs],
        [value for component in specs for value in component.mean],
        [value for component in specs for value in component.covariance],
        len(ids),
        dim,
        len(specs),
        float(covariance_floor),
    )
    n = len(ids)
    k = len(specs)
    responsibility_flat = payload["responsibilities"]
    elapsed = max(float(payload["elapsed_seconds"]), 0.0)
    responsibility_bytes = n * k * 8
    scratch_bytes = int(payload["scratch_bytes"])
    mass = math.fsum(responsibility_flat)
    metrics = Metrics(
        sample_count=n,
        component_count=k,
        pair_count=n * k,
        responsibility_bytes=responsibility_bytes,
        scratch_bytes=scratch_bytes,
        scratch_ratio=scratch_bytes / responsibility_bytes if responsibility_bytes else 0.0,
        elapsed_seconds=elapsed,
        pairs_per_second=(n * k / elapsed) if elapsed > 0.0 else 0.0,
        responsibility_mass=mass,
    )
    return EStepResult(
        sample_ids=ids,
        component_ids=[component.id for component in specs],
        responsibilities=ResponsibilityMatrix(responsibility_flat, n, k),
        assignments=payload["assignments"],
        components=_state_from_native(specs, payload, dim),
        log_likelihood=float(payload["log_likelihood"]),
        metrics=metrics,
        dim=dim,
        backend="native",
    )


def _repair_covariance(
    covariance: list[float],
    dim: int,
    floor: float,
) -> list[float]:
    matrix = list(covariance)
    for row in range(dim):
        for col in range(row + 1, dim):
            average = 0.5 * (matrix[row * dim + col] + matrix[col * dim + row])
            matrix[row * dim + col] = average
            matrix[col * dim + row] = average
        if matrix[row * dim + row] < floor:
            matrix[row * dim + row] = floor
    jitter = max(floor, 1e-300)
    for _attempt in range(24):
        try:
            _validate_positive_definite(matrix, dim)
            return matrix
        except ValueError:
            for axis in range(dim):
                matrix[axis * dim + axis] += jitter
            jitter *= 4.0
    raise ValueError("unable to repair covariance to positive definiteness")


def _validate_positive_definite(matrix: list[float], dim: int) -> None:
    lower = [0.0] * (dim * dim)
    for row in range(dim):
        for col in range(row + 1):
            value = matrix[row * dim + col]
            for inner in range(col):
                value -= lower[row * dim + inner] * lower[col * dim + inner]
            if row == col:
                if not (value > 0.0) or not math.isfinite(value):
                    raise ValueError("covariance is not positive definite")
                lower[row * dim + col] = math.sqrt(value)
            else:
                lower[row * dim + col] = value / lower[col * dim + col]


def update_model(
    components: Sequence[Any],
    estep: EStepResult,
    *,
    empty_policy: str = "freeze",
    empty_weight_floor: float = DEFAULT_EMPTY_WEIGHT_FLOOR,
    covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
) -> list[ComponentSpec]:
    """Apply one M-step using only this round's fresh sufficient statistics."""
    specs, dim = normalize_components(components)
    policy = empty_policy.lower()
    if policy not in {"freeze", "floor_weight"}:
        raise InputError("empty_policy must be 'freeze' or 'floor_weight'")
    if not math.isfinite(empty_weight_floor) or empty_weight_floor < 0.0:
        raise InputError("empty_weight_floor must be finite and non-negative")
    if estep.sample_ids and estep.component_ids != [component.id for component in specs]:
        raise InputError("E-step and component identities differ")
    if estep.sample_count != len(estep.sample_ids):
        raise InputError("E-step sample count is inconsistent")
    if estep.sample_count == 0:
        return specs

    sample_count = float(estep.sample_count)
    next_weights: list[float] = []
    next_means: list[list[float]] = []
    next_covariances: list[list[float]] = []
    for index, component in enumerate(specs):
        stats = estep.components[index].stats
        nk = stats.n
        if nk > 0.0:
            next_weights.append(nk / sample_count)
            mean = [value / nk for value in stats.sum_x]
            covariance = [0.0] * (dim * dim)
            for row in range(dim):
                for col in range(row, dim):
                    value = stats.sum_xx[row * dim + col] / nk
                    value -= mean[row] * mean[col]
                    covariance[row * dim + col] = value
                    covariance[col * dim + row] = value
            next_means.append(mean)
            next_covariances.append(_repair_covariance(covariance, dim, covariance_floor))
        else:
            next_weights.append(
                max(component.weight, empty_weight_floor)
                if policy == "floor_weight"
                else component.weight
            )
            next_means.append(list(component.mean))
            next_covariances.append(list(component.covariance))

    total_weight = math.fsum(next_weights)
    if not (total_weight > 0.0):
        raise ValueError("updated component weights have zero total mass")
    return [
        ComponentSpec(
            component.id,
            next_weights[index] / total_weight,
            next_means[index],
            next_covariances[index],
        )
        for index, component in enumerate(specs)
    ]


def _merge_shard_results(
    shard_ids: Sequence[str],
    results: Sequence[EStepResult],
) -> EStepResult:
    if not shard_ids or len(shard_ids) != len(results):
        raise InputError("at least one identified shard is required")
    ordered = sorted(zip(shard_ids, results), key=lambda item: item[0])
    if any(not shard_id for shard_id, _ in ordered):
        raise InputError("shard identity must not be empty")
    for index in range(1, len(ordered)):
        if ordered[index - 1][0] == ordered[index][0]:
            raise InputError(f"duplicate shard identity: {ordered[index][0]}")
        if ordered[index - 1][1].component_ids != ordered[index][1].component_ids:
            raise InputError("shards disagree on component identity order")
        if ordered[index - 1][1].dim != ordered[index][1].dim:
            raise InputError("shards disagree on dimension")

    sample_locations: dict[str, tuple[int, int]] = {}
    for shard_position, (_shard_id, result) in enumerate(ordered):
        for local_index, sample_id in enumerate(result.sample_ids):
            if sample_id in sample_locations:
                raise InputError(f"duplicate sample identity across shards: {sample_id}")
            sample_locations[sample_id] = (shard_position, local_index)

    first = ordered[0][1]
    k = first.component_count
    dim = first.dim
    n = len(sample_locations)
    sorted_ids = sorted(sample_locations)
    flat_responsibilities: list[float] = []
    assignments: list[int] = []
    for sample_id in sorted_ids:
        shard_position, local_index = sample_locations[sample_id]
        result = ordered[shard_position][1]
        row = result.responsibilities[local_index]
        flat_responsibilities.extend(row)

        local_assignment = result.assignments[local_index]
        local_component_id = result.component_ids[local_assignment]
        try:
            assignments.append(first.component_ids.index(local_component_id))
        except ValueError as exc:
            raise InputError("shards disagree on component identity") from exc

    states: list[ComponentState] = []
    for component_index, component_id in enumerate(first.component_ids):
        source = first.components[component_index]
        n_total = math.fsum(
            result.components[component_index].stats.n for _sid, result in ordered
        )
        sum_x = [
            math.fsum(
                result.components[component_index].stats.sum_x[axis]
                for _sid, result in ordered
            )
            for axis in range(dim)
        ]
        sum_xx: list[float] = []
        for entry in range(dim * dim):
            sum_xx.append(
                math.fsum(
                    result.components[component_index].stats.sum_xx[entry]
                    for _sid, result in ordered
                )
            )
        states.append(
            ComponentState(
                id=component_id,
                weight=source.weight,
                mean=list(source.mean),
                covariance=list(source.covariance),
                stats=ComponentStats(n_total, sum_x, sum_xx),
                empty=not (n_total > 0.0),
            )
        )

    elapsed = math.fsum(result.metrics.elapsed_seconds for _sid, result in ordered)
    responsibility_bytes = n * k * 8
    scratch_bytes = 2 * k * 8 + dim * 8
    mass = math.fsum(flat_responsibilities)
    metrics = Metrics(
        sample_count=n,
        component_count=k,
        pair_count=n * k,
        responsibility_bytes=responsibility_bytes,
        scratch_bytes=scratch_bytes,
        scratch_ratio=scratch_bytes / responsibility_bytes if responsibility_bytes else 0.0,
        elapsed_seconds=elapsed,
        pairs_per_second=(n * k / elapsed) if elapsed > 0.0 else 0.0,
        responsibility_mass=mass,
    )
    return EStepResult(
        sample_ids=sorted_ids,
        component_ids=list(first.component_ids),
        responsibilities=ResponsibilityMatrix(flat_responsibilities, n, k),
        assignments=assignments,
        components=states,
        log_likelihood=math.fsum(result.log_likelihood for _sid, result in ordered),
        metrics=metrics,
        dim=dim,
        backend="python" if any(result.backend == "python" for _sid, result in ordered) else "native",
    )


def compute_shards(
    shards: Sequence[Any],
    components: Sequence[Any],
    *,
    covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
    backend: str = "auto",
) -> EStepResult:
    """Compute worker-local responsibilities and merge by global identity."""
    specs, dim = normalize_components(components)
    normalized_shards = normalize_shards(shards, dim)
    results: list[EStepResult] = []
    shard_ids: list[str] = []
    for shard_id, raw_samples in normalized_shards:
        _vectors, flat, ids = normalize_samples(raw_samples, dim)
        results.append(
            compute_responsibilities(
                _vectors,
                specs,
                sample_ids=ids,
                covariance_floor=covariance_floor,
                backend=backend,
                normalize_weights=False,
            )
        )
        shard_ids.append(shard_id)
    return _merge_shard_results(shard_ids, results)


def run_em(
    samples: Sequence[Any],
    components: Sequence[Any],
    *,
    iterations: int = 1,
    sample_ids: Sequence[str] | None = None,
    empty_policy: str = "freeze",
    empty_weight_floor: float = DEFAULT_EMPTY_WEIGHT_FLOOR,
    covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
    backend: str = "auto",
    initial_empty: Sequence[bool] | None = None,
    initial_nonempty_updates: Sequence[int] | None = None,
) -> Trajectory:
    """Run a fixed number of E/M steps and retain a component-ID trace."""
    if int(iterations) < 0:
        raise InputError("iterations must be non-negative")
    iterations = int(iterations)
    current, dim = normalize_components(components)
    _vectors, _flat, ids = normalize_samples(samples, dim, sample_ids)
    trajectory = Trajectory(initial_model=list(current), final_model=list(current))
    if initial_empty is None:
        was_empty = [False] * len(current)
    else:
        was_empty = [bool(value) for value in initial_empty]
    if initial_nonempty_updates is None:
        nonempty_updates = [0] * len(current)
    else:
        nonempty_updates = [int(value) for value in initial_nonempty_updates]
    if len(was_empty) != len(current) or len(nonempty_updates) != len(current):
        raise InputError("initial component state has the wrong length")

    if iterations == 0:
        trajectory.final_estep = compute_responsibilities(
            _vectors,
            current,
            sample_ids=ids,
            covariance_floor=covariance_floor,
            backend=backend,
            normalize_weights=False,
        )
        return trajectory

    for iteration in range(1, iterations + 1):
        estep = compute_responsibilities(
            _vectors,
            current,
            sample_ids=ids,
            covariance_floor=covariance_floor,
            backend=backend,
            normalize_weights=False,
        )
        for index, component in enumerate(estep.components):
            empty_now = component.empty
            component.recovered = was_empty[index] and not empty_now
            if not empty_now:
                nonempty_updates[index] += 1
            component.nonempty_updates = nonempty_updates[index]
            was_empty[index] = empty_now
        next_model = update_model(
            current,
            estep,
            empty_policy=empty_policy,
            empty_weight_floor=empty_weight_floor,
            covariance_floor=covariance_floor,
        )
        step = UpdateStep(
            iteration=iteration,
            estep=estep,
            model_after=list(next_model),
            component_ids=list(estep.component_ids),
            weights_after=[component.weight for component in next_model],
            log_likelihood=estep.log_likelihood,
        )
        trajectory.steps.append(step)
        trajectory.final_estep = estep
        trajectory.final_model = list(next_model)
        current = next_model
    return trajectory


def run_em_shards(
    shards: Sequence[Any],
    components: Sequence[Any],
    *,
    iterations: int = 1,
    empty_policy: str = "freeze",
    empty_weight_floor: float = DEFAULT_EMPTY_WEIGHT_FLOOR,
    covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
    backend: str = "auto",
) -> Trajectory:
    """Run distributed E/M rounds, merging fresh worker statistics each round."""
    if int(iterations) < 0:
        raise InputError("iterations must be non-negative")
    iterations = int(iterations)
    current, dim = normalize_components(components)
    normalized_shards = normalize_shards(shards, dim)
    trajectory = Trajectory(initial_model=list(current), final_model=list(current))
    was_empty = [False] * len(current)
    nonempty_updates = [0] * len(current)

    if iterations == 0:
        trajectory.final_estep = compute_shards(
            normalized_shards,
            current,
            covariance_floor=covariance_floor,
            backend=backend,
        )
        return trajectory

    for iteration in range(1, iterations + 1):
        estep = compute_shards(
            normalized_shards,
            current,
            covariance_floor=covariance_floor,
            backend=backend,
        )
        for index, component in enumerate(estep.components):
            empty_now = component.empty
            component.recovered = was_empty[index] and not empty_now
            if not empty_now:
                nonempty_updates[index] += 1
            component.nonempty_updates = nonempty_updates[index]
            was_empty[index] = empty_now
        next_model = update_model(
            current,
            estep,
            empty_policy=empty_policy,
            empty_weight_floor=empty_weight_floor,
            covariance_floor=covariance_floor,
        )
        step = UpdateStep(
            iteration=iteration,
            estep=estep,
            model_after=list(next_model),
            component_ids=list(estep.component_ids),
            weights_after=[component.weight for component in next_model],
            log_likelihood=estep.log_likelihood,
        )
        trajectory.steps.append(step)
        trajectory.final_estep = estep
        trajectory.final_model = list(next_model)
        current = next_model
    return trajectory


responsibilities = compute_responsibilities
gmm_responsibilities = compute_responsibilities
gmm_responsibilities_sharded = compute_shards
