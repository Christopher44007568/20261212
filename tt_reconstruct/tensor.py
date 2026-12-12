"""Flat float64 tensor container used by the zero-dependency TT kernel."""

from __future__ import annotations

import array
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class TensorShapeError(ValueError):
    message: str

    def __str__(self) -> str:
        return self.message


def product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def normalize_shape(shape: Sequence[int] | None, size: int) -> tuple[int, ...]:
    if shape is None:
        return (size,)
    normalized = tuple(int(dimension) for dimension in shape)
    if any(dimension < 0 for dimension in normalized):
        raise TensorShapeError("tensor dimensions must be non-negative")
    if product(normalized) != size:
        raise TensorShapeError(
            f"shape {normalized} has {product(normalized)} elements but buffer has {size}"
        )
    return normalized


def flatten_nested(value: Any) -> tuple[array.array, tuple[int, ...]]:
    """Flatten rectangular nested lists/tuples in C order."""
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TensorShapeError("cannot flatten scalar/buffer as nested sequence")
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"unsupported nested sequence type: {type(value).__name__}")

    if not value:
        return array.array("d"), (0,)

    leaf_types = (int, float)
    if all(isinstance(item, leaf_types) and not isinstance(item, bool) for item in value):
        return array.array("d", (float(item) for item in value)), (len(value),)

    flattened_parts: list[array.array] = []
    child_shapes: list[tuple[int, ...]] = []
    for child in value:
        flat, child_shape = flatten_nested(child)
        flattened_parts.append(flat)
        child_shapes.append(child_shape)

    first_shape = child_shapes[0]
    if any(shape != first_shape for shape in child_shapes):
        raise TensorShapeError("nested tensor is not rectangular")

    flat = array.array("d")
    for part in flattened_parts:
        flat.extend(part)
    return flat, (len(value),) + first_shape


def _from_buffer_protocol(value: Any) -> Tensor | None:
    try:
        view = memoryview(value)
    except TypeError:
        return None

    if view.format == "":
        return None
    format_char = view.format.lstrip("@<>!= ")
    if format_char not in array.array.typecodes:
        return None
    try:
        raw = array.array(format_char)
        raw.frombytes(view.tobytes())
    except (TypeError, ValueError, MemoryError):
        return None

    data = raw if raw.typecode == "d" else array.array("d", raw)
    if view.shape:
        shape = tuple(int(dimension) for dimension in view.shape)
    else:
        shape = (len(data),)
    return Tensor(data, shape)


class Tensor:
    """A dense row-major float64 tensor backed by a compact ``array``."""

    __slots__ = ("data", "shape")

    def __init__(self, data: array.array, shape: Sequence[int] | None = None):
        if not isinstance(data, array.array):
            raise TypeError("Tensor data must be an array.array('d')")
        if data.typecode != "d":
            data = array.array("d", data)
        self.data = data
        self.shape = normalize_shape(shape, len(data))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def nbytes(self) -> int:
        return len(self.data) * self.data.itemsize

    def reshape(self, shape: Sequence[int]) -> Tensor:
        return Tensor(self.data, shape)

    def clone(self) -> Tensor:
        return Tensor(array.array("d", self.data), self.shape)

    def to_list(self) -> Any:
        if self.ndim == 0:
            return self.data[0] if self.data else None

        def build(offset: int, axis: int) -> list[Any]:
            dimension = self.shape[axis]
            if axis == self.ndim - 1:
                return [self.data[offset + index] for index in range(dimension)]
            stride = product(self.shape[axis + 1 :])
            return [
                build(offset + index * stride, axis + 1)
                for index in range(dimension)
            ]

        return build(0, 0)

    def to_numpy(self) -> Any:
        import numpy as np

        return np.frombuffer(self.data, dtype=np.float64).reshape(self.shape)

    def finite_report(self) -> dict[str, Any]:
        nan_count = 0
        inf_count = 0
        max_abs = 0.0
        for value in self.data:
            if math.isnan(value):
                nan_count += 1
            elif math.isinf(value):
                inf_count += 1
            else:
                absolute = abs(value)
                if absolute > max_abs:
                    max_abs = absolute
        return {
            "finite": nan_count == 0 and inf_count == 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "max_abs": max_abs,
        }

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, size={self.size})"


def as_tensor(value: Any, shape: Sequence[int] | None = None, *, name: str = "value") -> Tensor:
    if isinstance(value, Tensor):
        if shape is not None:
            return value.reshape(shape)
        return value

    if isinstance(value, array.array):
        data = value if value.typecode == "d" else array.array("d", value)
        return Tensor(data, shape)

    buffer_tensor = _from_buffer_protocol(value)
    if buffer_tensor is not None:
        if shape is not None:
            return buffer_tensor.reshape(shape)
        return buffer_tensor

    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            nested = value.tolist()
        except Exception:
            nested = None
        if nested is not None:
            flat, inferred_shape = flatten_nested(nested)
            return Tensor(flat, shape or inferred_shape)

    if isinstance(value, (list, tuple)):
        flat, inferred_shape = flatten_nested(value)
        return Tensor(flat, shape or inferred_shape)

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Tensor(array.array("d", [float(value)]), shape or (1,))

    raise TypeError(f"{name} must be array-like, got {type(value).__name__}")


def zeros_tensor(shape: Sequence[int]) -> Tensor:
    dimensions = tuple(int(dimension) for dimension in shape)
    return Tensor(array.array("d", [0.0]) * product(dimensions), dimensions)
