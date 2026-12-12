"""Public value objects with numpy-compatible and diagnostic access."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Iterator

import numpy as np


class DomainState(str, Enum):
    SPD = "spd"
    POSITIVE_SEMIDEFINITE = "positive_semidefinite"
    NON_POSITIVE_DEFINITE = "non_positive_definite"
    INDEFINITE = "indefinite"
    SINGULAR = "singular"
    INVALID = "invalid"

    def __str__(self) -> str:
        return self.value


class Policy(str, Enum):
    STRICT = "strict"
    REPORT = "report"
    RAISE = "raise"
    CLAMP = "clamp"
    REGULARIZE = "regularize"
    PSEUDO = "pseudo"

    def __str__(self) -> str:
        return self.value


class Matrix:
    """Small ndarray proxy exposing ``.data`` plus ndarray-like behaviour."""

    __slots__ = ("data",)

    def __init__(self, data: Any):
        array = np.asarray(data, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("Matrix data must be two-dimensional")
        self.data = np.array(array, dtype=np.float64, order="C", copy=True)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self) -> "Matrix":
        return Matrix(self.data.T)

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.data))) if self.data.size else 0.0

    @property
    def fro_norm(self) -> float:
        return float(np.linalg.norm(self.data))

    @property
    def array(self) -> np.ndarray:
        return self.data

    @property
    def matrix(self) -> np.ndarray:
        return self.data

    @property
    def values(self) -> np.ndarray:
        return self.data

    def copy(self) -> "Matrix":
        return Matrix(self.data)

    def to_numpy(self, *, copy: bool = False) -> np.ndarray:
        return self.data.copy() if copy else self.data

    def numpy(self, *, copy: bool = False) -> np.ndarray:
        return self.to_numpy(copy=copy)

    def tolist(self) -> list[list[float]]:
        return self.data.tolist()

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if dtype is None:
            return self.data
        return self.data.astype(dtype, copy=bool(copy))

    def __getitem__(self, item):
        return self.data[item]

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"Matrix(shape={self.shape}, dtype={self.dtype})"

    def __matmul__(self, other):
        return self.data @ _unwrap(other)

    def __rmatmul__(self, other):
        return _unwrap(other) @ self.data

    def __mul__(self, other):
        return self.data * _unwrap(other)

    def __rmul__(self, other):
        return _unwrap(other) * self.data

    def __add__(self, other):
        return self.data + _unwrap(other)

    def __radd__(self, other):
        return _unwrap(other) + self.data

    def __sub__(self, other):
        return self.data - _unwrap(other)

    def __rsub__(self, other):
        return _unwrap(other) - self.data

    def __neg__(self):
        return -self.data


class IdentitySequence(list):
    """List that compares equal to any sequence with the same values."""

    def __eq__(self, other: Any) -> bool:
        try:
            return list(self) == list(other)
        except TypeError:
            return False

    def __hash__(self) -> int:
        return hash(tuple(self))


def _unwrap(value: Any) -> Any:
    return value.data if isinstance(value, Matrix) else value


class ErrorMetric(float):
    """A scalar float that also carries matrix and norm diagnostics."""

    def __new__(
        cls,
        value: float,
        *,
        data: Any | None = None,
        max_abs: float | None = None,
        fro: float | None = None,
        relative_fro: float | None = None,
    ):
        obj = float.__new__(cls, float(value))
        obj.data = None if data is None else np.asarray(data, dtype=np.float64)
        obj.max_abs = float(value if max_abs is None else max_abs)
        obj.fro = float(0.0 if fro is None else fro)
        obj.relative_fro = float(0.0 if relative_fro is None else relative_fro)
        return obj

    @property
    def error(self) -> float:
        return float(self)

    @property
    def absolute(self) -> float:
        return float(self)

    @property
    def relative(self) -> float:
        return self.relative_fro

    @property
    def value(self) -> float:
        return float(self)

    @property
    def scalar(self) -> float:
        return float(self)

    def __repr__(self) -> str:
        return f"ErrorMetric({float(self):.6g})"


@dataclass(frozen=True)
class EigenState:
    values: np.ndarray
    vectors: Matrix
    positive_count: int = 0
    negative_count: int = 0
    zero_count: int = 0
    condition_number: float = float("inf")
    min_eigenvalue: float = float("nan")
    max_eigenvalue: float = float("nan")
    min_positive_eigenvalue: float = float("nan")
    max_abs_eigenvalue: float = float("nan")
    off_diagonal_norm: float = 0.0
    sweeps: int = 0

    @property
    def eigenvalues(self) -> np.ndarray:
        return self.values

    @property
    def eigenvectors(self) -> Matrix:
        return self.vectors

    @property
    def spectral_radius(self) -> float:
        return self.max_abs_eigenvalue

    @property
    def condition(self) -> float:
        return self.condition_number

    @property
    def positive_eigenvalues(self) -> np.ndarray:
        return self.values[self.values > 0]

    def as_dict(self) -> dict[str, Any]:
        return {
            "values": self.values.tolist(),
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "zero_count": self.zero_count,
            "condition_number": self.condition_number,
            "min_eigenvalue": self.min_eigenvalue,
            "max_eigenvalue": self.max_eigenvalue,
            "min_positive_eigenvalue": self.min_positive_eigenvalue,
            "max_abs_eigenvalue": self.max_abs_eigenvalue,
            "off_diagonal_norm": self.off_diagonal_norm,
            "sweeps": self.sweeps,
        }

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]

    def keys(self):
        return self.as_dict().keys()


@dataclass
class TransformResult:
    transform: Matrix
    reconstruction_error: ErrorMetric
    gradient: Matrix
    eigenvalues: np.ndarray
    eigenvectors: Matrix
    eigen_state: EigenState
    residual: ErrorMetric
    reconstruction: Matrix
    domain_state: DomainState = DomainState.SPD
    status: str = "ok"
    ok: bool = True
    condition_number: float = float("nan")
    input_asymmetry: float = 0.0
    input_asymmetry_fro_relative: float = 0.0
    gradient_symmetry_max_abs: float = 0.0
    output_symmetry_max_abs: float = 0.0
    scratch_bytes: int = 0
    input_bytes: int = 0
    workspace_ratio: float = 0.0
    native_seconds: float = 0.0
    wall_seconds: float = 0.0
    jacobi_sweeps: int = 0
    method: str = "python"
    generation: Any = None
    block_ids: tuple[Any, ...] = ()
    canonical_tail_range: tuple[int, int] | None = None
    tail_complete: bool = True
    empty_chunks_retained: tuple[Any, ...] = ()
    matrix_identity: str = ""
    duplicate_deliveries: int = 0
    upstream: Matrix | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def state(self) -> DomainState:
        return self.domain_state

    @property
    def condition(self) -> float:
        return self.condition_number

    @property
    def residual_max_abs(self) -> float:
        return float(self.residual)

    @property
    def residual_fro(self) -> float:
        return self.residual.fro

    @property
    def residual_relative_fro(self) -> float:
        return self.residual.relative_fro

    @property
    def reconstruction_max_abs(self) -> float:
        return float(self.reconstruction_error)

    @property
    def reconstruction_fro(self) -> float:
        return self.reconstruction_error.fro

    @property
    def transform_result(self) -> Matrix:
        return self.transform

    @property
    def input_gradient(self) -> Matrix:
        return self.gradient

    @property
    def d_input(self) -> Matrix:
        return self.gradient

    @property
    def matrix_id(self) -> str:
        return self.matrix_identity

    @property
    def native_scratch_bytes(self) -> int:
        return self.scratch_bytes

    @property
    def workspace_to_input_ratio(self) -> float:
        return self.workspace_ratio

    @property
    def input_asymmetry_fro_rel(self) -> float:
        return self.input_asymmetry_fro_relative

    @property
    def max_abs_eigenvalue(self) -> float:
        return self.eigen_state.max_abs_eigenvalue

    @property
    def min_eigenvalue(self) -> float:
        return self.eigen_state.min_eigenvalue

    @property
    def max_eigenvalue(self) -> float:
        return self.eigen_state.max_eigenvalue

    @property
    def min_positive_eigenvalue(self) -> float:
        return self.eigen_state.min_positive_eigenvalue

    @property
    def positive_count(self) -> int:
        return self.eigen_state.positive_count

    @property
    def negative_count(self) -> int:
        return self.eigen_state.negative_count

    @property
    def zero_count(self) -> int:
        return self.eigen_state.zero_count

    @property
    def fingerprint(self) -> str:
        return self.matrix_identity

    @property
    def identity(self) -> str:
        return self.matrix_identity

    @property
    def transform_matrix(self) -> Matrix:
        return self.transform

    @property
    def reconstruction_residual(self) -> Matrix:
        return self.reconstruction

    def backward(self, upstream: Any = None) -> Matrix:
        from .numerics import backward_from_decomposition

        if not self.ok:
            return Matrix(np.full_like(self.transform.data, np.nan))
        if upstream is None:
            upstream = self.transform.data
        data = backward_from_decomposition(
            self.eigenvalues,
            self.eigenvectors.data,
            upstream,
            positive_mask=self.eigenvalues > 0,
        )
        return Matrix(data)

    def to_dict(self, *, include_arrays: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "ok": self.ok,
            "domain_state": self.domain_state.value,
            "condition_number": self.condition_number,
            "reconstruction_error": float(self.reconstruction_error),
            "residual_max_abs": float(self.residual),
            "residual_fro": self.residual.fro,
            "residual_relative_fro": self.residual.relative_fro,
            "input_asymmetry": self.input_asymmetry,
            "input_asymmetry_fro_relative": self.input_asymmetry_fro_relative,
            "output_symmetry_max_abs": self.output_symmetry_max_abs,
            "gradient_symmetry_max_abs": self.gradient_symmetry_max_abs,
            "scratch_bytes": self.scratch_bytes,
            "input_bytes": self.input_bytes,
            "workspace_ratio": self.workspace_ratio,
            "native_seconds": self.native_seconds,
            "wall_seconds": self.wall_seconds,
            "jacobi_sweeps": self.jacobi_sweeps,
            "method": self.method,
            "generation": self.generation,
            "block_ids": list(self.block_ids),
            "canonical_tail_range": self.canonical_tail_range,
            "tail_complete": self.tail_complete,
            "empty_chunks_retained": list(self.empty_chunks_retained),
            "matrix_identity": self.matrix_identity,
            "duplicate_deliveries": self.duplicate_deliveries,
            "eigen_state": self.eigen_state.as_dict(),
        }
        if include_arrays:
            payload["transform"] = self.transform.data.tolist()
            payload["gradient"] = self.gradient.data.tolist()
            payload["reconstruction"] = self.reconstruction.data.tolist()
        return payload

    as_dict = to_dict

    def to_json(self, *, include_arrays: bool = False) -> str:
        import json

        return json.dumps(self.to_dict(include_arrays=include_arrays), ensure_ascii=False, indent=2)

