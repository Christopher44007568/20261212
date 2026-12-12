"""Input normalization shared by the public API and reference implementation."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from ._types import ComponentSpec


class InputError(ValueError):
    pass


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise InputError(f"{name} must be finite")
    return number


def _stable_generated_id(prefix: str, index: int) -> str:
    return f"{prefix}{index:09d}"


def _diagonal_covariance(variances: Sequence[Any], dim: int) -> list[float]:
    if len(variances) != dim:
        raise InputError("variances must have one entry per dimension")
    covariance = [0.0] * (dim * dim)
    for axis, raw in enumerate(variances):
        value = _finite(raw, "variance")
        if value < 0.0:
            raise InputError("variances must be non-negative")
        covariance[axis * dim + axis] = value
    return covariance


def _component_from_dict(raw: dict[str, Any], index: int, dim: int | None) -> ComponentSpec:
    component_id = str(raw.get("id", raw.get("identity", _stable_generated_id("c", index))))
    if not component_id:
        raise InputError("component identity must not be empty")
    mean_raw = raw.get("mean")
    if mean_raw is None:
        raise InputError(f"component {component_id} is missing a mean")
    mean = (
        [_finite(mean_raw, "mean entry")]
        if isinstance(mean_raw, (int, float))
        else [_finite(value, "mean entry") for value in mean_raw]
    )
    if not mean:
        raise InputError("component mean must not be empty")
    if dim is not None and len(mean) != dim:
        raise InputError("all components must have the same dimension")
    actual_dim = len(mean)
    if "covariance" in raw:
        covariance_raw = raw["covariance"]
        if isinstance(covariance_raw, (int, float)):
            covariance = [0.0] * (actual_dim * actual_dim)
            value = _finite(covariance_raw, "covariance")
            if value < 0.0:
                raise InputError("covariance must be non-negative")
            for axis in range(actual_dim):
                covariance[axis * actual_dim + axis] = value
        else:
            covariance = [_finite(value, "covariance entry") for value in covariance_raw]
            if len(covariance) != actual_dim * actual_dim:
                raise InputError("covariance must be d*d row-major")
    elif "variances" in raw:
        covariance = _diagonal_covariance(raw["variances"], actual_dim)
    elif "variance" in raw:
        variance = _finite(raw["variance"], "variance")
        if variance < 0.0:
            raise InputError("variance must be non-negative")
        covariance = [0.0] * (actual_dim * actual_dim)
        for axis in range(actual_dim):
            covariance[axis * actual_dim + axis] = variance
    else:
        raise InputError(f"component {component_id} is missing covariance")
    weight = _finite(raw.get("weight", 1.0), "component weight")
    if weight < 0.0:
        raise InputError("component weight must be non-negative")
    return ComponentSpec(component_id, weight, mean, covariance)


def normalize_components(
    components: Sequence[Any],
    *,
    normalize_weights: bool = True,
) -> tuple[list[ComponentSpec], int]:
    if not components:
        raise InputError("at least one component is required")
    normalized: list[ComponentSpec] = []
    dim: int | None = None
    seen: set[str] = set()
    for index, raw in enumerate(components):
        if isinstance(raw, ComponentSpec):
            component = ComponentSpec(
                str(raw.id),
                _finite(raw.weight, "component weight"),
                [_finite(value, "mean entry") for value in raw.mean],
                [_finite(value, "covariance entry") for value in raw.covariance],
            )
            if dim is not None and len(component.mean) != dim:
                raise InputError("all components must have the same dimension")
            dim = len(component.mean)
            if len(component.covariance) != dim * dim:
                raise InputError("covariance must be d*d row-major")
        elif isinstance(raw, dict):
            component = _component_from_dict(raw, index, dim)
            dim = len(component.mean)
        elif isinstance(raw, (tuple, list)) and len(raw) >= 3:
            weight = _finite(raw[0], "component weight")
            mean = [_finite(value, "mean entry") for value in raw[1]]
            covariance_values = [_finite(value, "covariance entry") for value in raw[2]]
            actual_dim = len(mean)
            covariance = _diagonal_covariance(covariance_values, actual_dim) if (
                len(covariance_values) == actual_dim
                and len(covariance_values) != actual_dim * actual_dim
            ) else covariance_values
            component = ComponentSpec(
                str(raw[3]) if len(raw) > 3 else _stable_generated_id("c", index),
                weight,
                mean,
                covariance,
            )
            if dim is not None and actual_dim != dim:
                raise InputError("all components must have the same dimension")
            dim = actual_dim
        else:
            raise InputError(f"unsupported component at index {index}")

        if not component.id or component.id in seen:
            raise InputError(f"duplicate or empty component identity: {component.id}")
        seen.add(component.id)
        if component.weight < 0.0:
            raise InputError("component weight must be non-negative")
        if not component.mean:
            raise InputError("component mean must not be empty")
        actual_dim = len(component.mean)
        if len(component.covariance) != actual_dim * actual_dim:
            raise InputError("covariance must be d*d row-major")
        for row in range(actual_dim):
            for col in range(actual_dim):
                left = component.covariance[row * actual_dim + col]
                right = component.covariance[col * actual_dim + row]
                tolerance = 1e-18 * max(1.0, abs(left) + abs(right))
                if abs(left - right) > tolerance:
                    raise InputError("covariance must be symmetric")
        normalized.append(component)
        dim = actual_dim

    if dim is None or dim == 0:
        raise InputError("dimension must be positive")
    total_weight = math.fsum(component.weight for component in normalized)
    if not (total_weight > 0.0):
        raise InputError("component weights must have positive total mass")
    if normalize_weights:
        normalized = [
            ComponentSpec(
                component.id,
                component.weight / total_weight,
                component.mean,
                component.covariance,
            )
            for component in normalized
        ]
    return normalized, dim


def normalize_samples(
    samples: Sequence[Any],
    dim: int,
    sample_ids: Sequence[str] | None = None,
) -> tuple[list[Any], list[float], list[str]]:
    if sample_ids is not None and len(sample_ids) != len(samples):
        raise InputError("sample_ids has the wrong length")
    ids: list[str] = []
    vectors: list[Any] = []
    flat: list[float] = []
    seen: set[str] = set()
    for index, raw in enumerate(samples):
        if sample_ids is not None:
            identity = str(sample_ids[index])
        elif isinstance(raw, dict):
            identity = str(raw.get("id", raw.get("sample_id", _stable_generated_id("s", index))))
        else:
            identity = _stable_generated_id("s", index)
        if not identity:
            raise InputError("sample identity must not be empty")
        if identity in seen:
            raise InputError(f"duplicate sample identity: {identity}")
        seen.add(identity)
        values_raw = raw.get("x") if isinstance(raw, dict) else raw
        if values_raw is None:
            raise InputError(f"sample {identity} is missing x")
        values = (
            [_finite(values_raw, "sample value")]
            if isinstance(values_raw, (int, float))
            else [_finite(value, "sample value") for value in values_raw]
        )
        if len(values) != dim:
            raise InputError(f"sample {identity} has the wrong dimension")
        ids.append(identity)
        vectors.append(values)
        flat.extend(values)
    return vectors, flat, ids


def normalize_shards(
    shards: Sequence[Any],
    dim: int,
) -> list[tuple[str, list[Any]]]:
    if not shards:
        raise InputError("at least one shard is required")
    normalized: list[tuple[str, list[Any]]] = []
    seen: set[str] = set()
    for index, raw in enumerate(shards):
        if isinstance(raw, dict):
            shard_id = str(raw.get("id", raw.get("shard_id", _stable_generated_id("shard", index))))
            samples = raw.get("samples", [])
        elif isinstance(raw, (tuple, list)) and len(raw) == 2:
            shard_id = str(raw[0])
            samples = raw[1]
        else:
            raise InputError(f"unsupported shard at index {index}")
        if not shard_id:
            raise InputError("shard identity must not be empty")
        if shard_id in seen:
            raise InputError(f"duplicate shard identity: {shard_id}")
        seen.add(shard_id)
        if not isinstance(samples, Iterable):
            raise InputError("shard samples must be iterable")
        for sample in samples:
            values_raw = sample.get("x") if isinstance(sample, dict) else sample
            if values_raw is None:
                raise InputError("shard sample is missing x")
            if isinstance(values_raw, (int, float)):
                if dim != 1:
                    raise InputError("shard sample has the wrong dimension")
            elif len(values_raw) != dim:
                raise InputError("shard sample has the wrong dimension")
        normalized.append((shard_id, list(samples)))
    return normalized
