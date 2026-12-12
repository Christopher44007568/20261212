"""Centralized reference contractions and the pure-Python fallback."""

from __future__ import annotations

import array
import math
from decimal import Decimal, getcontext
from typing import Sequence

from .tensor import Tensor, as_tensor, product


def validate_tt_shapes(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor],
) -> None:
    dims = tuple(int(d) for d in dims)
    ranks = tuple(int(r) for r in ranks)
    if len(dims) != len(cores):
        raise ValueError("one core is required for every tensor dimension")
    if len(ranks) != len(dims) + 1:
        raise ValueError("ranks must contain m+1 boundary/bond ranks")
    if ranks[0] != 1 or ranks[-1] != 1:
        raise ValueError("Tensor Train boundary ranks must both be 1")
    for k, (dimension, core) in enumerate(zip(dims, cores)):
        expected = (ranks[k], dimension, ranks[k + 1])
        if core.shape != expected:
            raise ValueError(
                f"core {k} shape {core.shape} does not match expected {expected}"
            )


def decode_coordinates(index: int, dims: Sequence[int]) -> list[int]:
    coordinates = [0] * len(dims)
    quotient = index
    for k in range(len(dims) - 1, -1, -1):
        coordinates[k] = quotient % dims[k]
        quotient //= dims[k]
    return coordinates


def reconstruct_python(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor],
    *,
    isolate_nonfinite: bool = False,
) -> Tensor:
    validate_tt_shapes(dims, ranks, cores)
    total = product(dims)
    output = [0.0] * total

    for index in range(total):
        coordinates = decode_coordinates(index, dims)
        vector = [1.0]
        for k, core in enumerate(cores):
            left_rank = ranks[k]
            right_rank = ranks[k + 1]
            dimension = dims[k]
            coordinate = coordinates[k]
            next_vector = [0.0] * right_rank
            data = core.data
            for a in range(left_rank):
                left_value = vector[a]
                base = (a * dimension + coordinate) * right_rank
                for b in range(right_rank):
                    value = data[base + b]
                    if isolate_nonfinite and not math.isfinite(value):
                        value = 0.0
                    next_vector[b] += left_value * value
            vector = next_vector
        output[index] = vector[0]

    return Tensor(array.array("d", output), tuple(dims))


def gradients_python(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor],
    upstream: Tensor,
    *,
    isolate_nonfinite: bool = False,
) -> list[Tensor]:
    validate_tt_shapes(dims, ranks, cores)
    if upstream.shape != tuple(dims):
        raise ValueError(f"upstream shape {upstream.shape} != tensor shape {tuple(dims)}")

    total = product(dims)
    gradients = [
        Tensor(array.array("d", [0.0]) * core.size, core.shape)
        for core in cores
    ]

    for index in range(total):
        coordinates = decode_coordinates(index, dims)
        left_vectors: list[list[float]] = [[1.0]]
        for k, core in enumerate(cores):
            left_rank = ranks[k]
            right_rank = ranks[k + 1]
            dimension = dims[k]
            coordinate = coordinates[k]
            current = left_vectors[-1]
            next_vector = [0.0] * right_rank
            data = core.data
            for a in range(left_rank):
                base = (a * dimension + coordinate) * right_rank
                for b in range(right_rank):
                    value = data[base + b]
                    if isolate_nonfinite and not math.isfinite(value):
                        value = 0.0
                    next_vector[b] += current[a] * value
            left_vectors.append(next_vector)

        right_vector = [float(upstream.data[index])]
        if isolate_nonfinite and not math.isfinite(right_vector[0]):
            right_vector[0] = 0.0

        for k in range(len(cores) - 1, -1, -1):
            core = cores[k]
            gradient = gradients[k].data
            left = left_vectors[k]
            left_rank = ranks[k]
            right_rank = ranks[k + 1]
            dimension = dims[k]
            coordinate = coordinates[k]
            data = core.data

            for a in range(left_rank):
                base = (a * dimension + coordinate) * right_rank
                for b in range(right_rank):
                    gradient[base + b] += left[a] * right_vector[b]

            previous_vector = [0.0] * left_rank
            for a in range(left_rank):
                total_value = 0.0
                base = (a * dimension + coordinate) * right_rank
                for b in range(right_rank):
                    value = data[base + b]
                    if isolate_nonfinite and not math.isfinite(value):
                        value = 0.0
                    total_value += right_vector[b] * value
                previous_vector[a] = total_value
            right_vector = previous_vector

    return gradients


def decimal_reference(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor | Sequence[Sequence[float]]],
    upstream: Tensor | None = None,
    *,
    precision: int = 60,
) -> tuple[list[float], list[list[float]]]:
    """High-precision centralized reference for small acceptance cases."""
    getcontext().prec = precision
    canonical_cores = [as_tensor(core, name="core") for core in cores]
    validate_tt_shapes(dims, ranks, canonical_cores)
    total = product(dims)
    if upstream is None:
        upstream_values = [Decimal(1)] * total
    else:
        upstream_tensor = as_tensor(upstream, shape=tuple(dims), name="upstream")
        upstream_values = [Decimal(value) for value in upstream_tensor.data]

    decimal_cores = [
        [Decimal(value) for value in core.data] for core in canonical_cores
    ]
    output: list[float] = []
    gradients = [[Decimal(0) for _ in core.data] for core in canonical_cores]

    for index in range(total):
        coordinates = decode_coordinates(index, dims)
        left_vectors = [[Decimal(1)]]
        for k, core in enumerate(canonical_cores):
            next_vector = [Decimal(0)] * ranks[k + 1]
            for a in range(ranks[k]):
                base = (a * dims[k] + coordinates[k]) * ranks[k + 1]
                for b in range(ranks[k + 1]):
                    next_vector[b] += left_vectors[-1][a] * decimal_cores[k][base + b]
            left_vectors.append(next_vector)
        output.append(float(left_vectors[-1][0]))

        right_vector = [upstream_values[index]]
        for k in range(len(canonical_cores) - 1, -1, -1):
            for a in range(ranks[k]):
                base = (a * dims[k] + coordinates[k]) * ranks[k + 1]
                for b in range(ranks[k + 1]):
                    gradients[k][base + b] += left_vectors[k][a] * right_vector[b]
            previous = [Decimal(0)] * ranks[k]
            for a in range(ranks[k]):
                base = (a * dims[k] + coordinates[k]) * ranks[k + 1]
                for b in range(ranks[k + 1]):
                    previous[a] += right_vector[b] * decimal_cores[k][base + b]
            right_vector = previous

    return output, [[float(value) for value in gradient] for gradient in gradients]
