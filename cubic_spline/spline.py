"""Public Python interface for the native cubic spline kernel."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Iterable, Sequence

from . import _native


class BoundaryMode(IntEnum):
    NATURAL = _native.CSPLINE_NATURAL
    CLAMPED = _native.CSPLINE_CLAMPED


class IntervalState(IntEnum):
    ACTIVE = _native.CSPLINE_INTERVAL_ACTIVE
    EMPTY = _native.CSPLINE_INTERVAL_EMPTY
    NONE = _native.CSPLINE_INTERVAL_NONE


class QueryState(IntEnum):
    INSIDE = _native.CSPLINE_QUERY_INSIDE
    LEFT_BOUNDARY = _native.CSPLINE_QUERY_LEFT_BOUNDARY
    AT_KNOT = _native.CSPLINE_QUERY_AT_KNOT
    RIGHT_BOUNDARY = _native.CSPLINE_QUERY_RIGHT_BOUNDARY
    OUTSIDE = _native.CSPLINE_QUERY_OUTSIDE


class SplineError(ValueError):
    def __init__(self, status: int):
        self.status = int(status)
        self.message = _native.status_message(self.status)
        super().__init__(f"{self.message} (status {self.status})")


@dataclass(frozen=True, slots=True)
class QueryResult:
    x: float
    value: float
    derivative: float
    left_node: int
    right_node: int
    interval_index: int
    segment_index: int
    interval_state: IntervalState
    state: QueryState

    def as_dict(self) -> dict[str, object]:
        return {
            "x": self.x,
            "value": self.value,
            "derivative": self.derivative,
            "left_node": self.left_node,
            "right_node": self.right_node,
            "interval_index": self.interval_index,
            "segment_index": self.segment_index,
            "interval_state": self.interval_state.name.lower(),
            "state": self.state.name.lower(),
        }


@dataclass(frozen=True, slots=True)
class IntervalInfo:
    index: int
    left_node: int
    right_node: int
    segment_index: int
    x0: float
    x1: float
    state: IntervalState

    def as_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "left_node": self.left_node,
            "right_node": self.right_node,
            "segment_index": self.segment_index,
            "x0": self.x0,
            "x1": self.x1,
            "state": self.state.name.lower(),
        }


def _query_result(x: float, native: _native.NativeQuery) -> QueryResult:
    return QueryResult(
        x=x,
        value=native.value,
        derivative=native.derivative,
        left_node=native.left_node,
        right_node=native.right_node,
        interval_index=native.interval_index,
        segment_index=native.segment_index,
        interval_state=IntervalState(native.interval_state),
        state=QueryState(native.state),
    )


def _interval_info(native: _native.NativeInterval) -> IntervalInfo:
    return IntervalInfo(
        index=native.index,
        left_node=native.left_node,
        right_node=native.right_node,
        segment_index=native.segment_index,
        x0=native.x0,
        x1=native.x1,
        state=IntervalState(native.state),
    )


class Spline:
    """Immutable cubic spline over nondecreasing control points."""

    __slots__ = ("_handle",)

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        *,
        boundary: str | BoundaryMode = "natural",
        left_derivative: float | None = None,
        right_derivative: float | None = None,
    ) -> None:
        self._handle: int | None = None
        if isinstance(boundary, str):
            normalized = boundary.strip().lower().replace("_", "-")
            if normalized in {"natural", "natural-cubic"}:
                mode = BoundaryMode.NATURAL
            elif normalized in {"clamped", "clamp"}:
                mode = BoundaryMode.CLAMPED
            else:
                raise ValueError("boundary must be 'natural' or 'clamped'")
        else:
            mode = BoundaryMode(boundary)
        if mode == BoundaryMode.CLAMPED:
            if left_derivative is None or right_derivative is None:
                raise ValueError("clamped spline requires both boundary derivatives")
        else:
            left_derivative = 0.0
            right_derivative = 0.0

        xs: list[float] = []
        ys: list[float] = []
        for point in points:
            if len(point) != 2:
                raise ValueError("each control point must contain exactly x and y")
            xs.append(float(point[0]))
            ys.append(float(point[1]))
        if not xs:
            raise SplineError(_native.CSPLINE_EMPTY_INPUT)
        x_array = (ctypes.c_double * len(xs))(*xs)
        y_array = (ctypes.c_double * len(ys))(*ys)
        status = ctypes.c_int(-1)
        handle = _native.LIB.cspline_create(
            x_array,
            y_array,
            len(xs),
            int(mode),
            float(left_derivative or 0.0),
            float(right_derivative or 0.0),
            ctypes.byref(status),
        )
        if not handle:
            raise SplineError(status.value)
        self._handle = int(handle)

    @classmethod
    def _from_handle(cls, handle: int) -> "Spline":
        instance = cls.__new__(cls)
        instance._handle = int(handle)
        return instance

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview) -> "Spline":
        raw = bytes(data)
        if not raw:
            raise SplineError(_native.CSPLINE_BAD_SERIALIZATION)
        buffer = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        status = ctypes.c_int(-1)
        handle = _native.LIB.cspline_deserialize(
            buffer, len(raw), ctypes.byref(status)
        )
        if not handle:
            raise SplineError(status.value)
        return cls._from_handle(handle)

    def close(self) -> None:
        if self._handle is not None:
            _native.LIB.cspline_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Spline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __copy__(self) -> "Spline":
        return type(self).from_bytes(self.to_bytes())

    def __deepcopy__(self, memo: dict[int, object]) -> "Spline":
        del memo
        return type(self).from_bytes(self.to_bytes())

    def _require_handle(self) -> int:
        if self._handle is None:
            raise SplineError(_native.CSPLINE_INVALID_STATE)
        return self._handle

    @property
    def valid(self) -> bool:
        return self._handle is not None

    @property
    def control_count(self) -> int:
        return int(_native.LIB.cspline_control_count(self._require_handle()))

    @property
    def knot_count(self) -> int:
        return int(_native.LIB.cspline_knot_count(self._require_handle()))

    @property
    def segment_count(self) -> int:
        return int(_native.LIB.cspline_segment_count(self._require_handle()))

    @property
    def interval_count(self) -> int:
        return int(_native.LIB.cspline_interval_count(self._require_handle()))

    @property
    def empty_interval_count(self) -> int:
        return int(
            _native.LIB.cspline_empty_interval_count(self._require_handle())
        )

    @property
    def duplicate_group_count(self) -> int:
        return int(
            _native.LIB.cspline_duplicate_group_count(self._require_handle())
        )

    @property
    def storage_bytes(self) -> int:
        return int(_native.LIB.cspline_storage_bytes(self._require_handle()))

    @property
    def boundary_mode(self) -> BoundaryMode:
        return BoundaryMode(
            _native.LIB.cspline_get_boundary_mode(self._require_handle())
        )

    @property
    def domain(self) -> tuple[float, float]:
        handle = self._require_handle()
        return (
            float(_native.LIB.cspline_domain_start(handle)),
            float(_native.LIB.cspline_domain_end(handle)),
        )

    @property
    def identity(self) -> tuple[int, int]:
        hi = ctypes.c_uint64()
        lo = ctypes.c_uint64()
        _native.LIB.cspline_identity(
            self._require_handle(), ctypes.byref(hi), ctypes.byref(lo)
        )
        return (int(hi.value), int(lo.value))

    def evaluate(self, x: float) -> QueryResult:
        native = _native.NativeQuery()
        value = float(x)
        status = _native.LIB.cspline_evaluate(
            self._require_handle(), value, ctypes.byref(native)
        )
        if status != _native.CSPLINE_OK:
            raise SplineError(status)
        return _query_result(value, native)

    def evaluate_many(self, values: Iterable[float]) -> list[QueryResult]:
        queries = [float(value) for value in values]
        if not queries:
            return []
        x_array = (ctypes.c_double * len(queries))(*queries)
        out = (_native.NativeQuery * len(queries))()
        status = _native.LIB.cspline_evaluate_many(
            self._require_handle(), x_array, len(queries), out
        )
        if status != _native.CSPLINE_OK:
            raise SplineError(status)
        return [
            _query_result(queries[index], out[index])
            for index in range(len(queries))
        ]

    def interval(self, index: int) -> IntervalInfo:
        native = _native.NativeInterval()
        status = _native.LIB.cspline_interval_at(
            self._require_handle(), int(index), ctypes.byref(native)
        )
        if status != _native.CSPLINE_OK:
            raise SplineError(status)
        return _interval_info(native)

    def intervals(self) -> list[IntervalInfo]:
        return [self.interval(index) for index in range(self.interval_count)]

    def empty_intervals(self) -> list[int]:
        handle = self._require_handle()
        count = int(_native.LIB.cspline_copy_empty_intervals(handle, None, 0))
        if count == 0:
            return []
        out = (ctypes.c_uint32 * count)()
        copied = int(
            _native.LIB.cspline_copy_empty_intervals(handle, out, count)
        )
        if copied != count:
            raise SplineError(_native.CSPLINE_INVALID_STATE)
        return [int(out[index]) for index in range(count)]

    def to_bytes(self) -> bytes:
        handle = self._require_handle()
        size = int(_native.LIB.cspline_serialized_size(handle))
        if size == 0:
            raise SplineError(_native.CSPLINE_INVALID_STATE)
        out = (ctypes.c_uint8 * size)()
        written = ctypes.c_size_t(0)
        status = _native.LIB.cspline_serialize(
            handle, out, size, ctypes.byref(written)
        )
        if status != _native.CSPLINE_OK or written.value != size:
            raise SplineError(status if status != _native.CSPLINE_OK else
                              _native.CSPLINE_INVALID_STATE)
        return bytes(out)

    def serialize(self) -> bytes:
        return self.to_bytes()

    @classmethod
    def deserialize(cls, data: bytes | bytearray | memoryview) -> "Spline":
        return cls.from_bytes(data)

    def __repr__(self) -> str:
        if not self.valid:
            return "Spline(invalid)"
        start, end = self.domain
        return (
            f"Spline(controls={self.control_count}, knots={self.knot_count}, "
            f"domain=({start!r}, {end!r}), boundary={self.boundary_mode.name.lower()})"
        )


def build(
    points: Sequence[Sequence[float]],
    *,
    boundary: str | BoundaryMode = "natural",
    left_derivative: float | None = None,
    right_derivative: float | None = None,
) -> Spline:
    return Spline(
        points,
        boundary=boundary,
        left_derivative=left_derivative,
        right_derivative=right_derivative,
    )


def evaluate(points: Sequence[Sequence[float]], x: float, **kwargs: object) -> QueryResult:
    with Spline(points, **kwargs) as spline:
        return spline.evaluate(x)


def is_finite_query(result: QueryResult) -> bool:
    return math.isfinite(result.value) and math.isfinite(result.derivative)
