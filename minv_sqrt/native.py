"""ctypes bridge to the optional C++ Jacobi kernel."""

from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import MisqrtError
from .numerics import as_square_matrix, normalize_policy
from .types import Policy

_LOCK = threading.Lock()
_LIBRARY: ctypes.CDLL | None = None
_LIBRARY_PATH: Path | None = None


class _Stats(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int),
        ("policy", ctypes.c_int),
        ("symmetrize", ctypes.c_int),
        ("compute_gradient", ctypes.c_int),
        ("jacobi_sweeps", ctypes.c_int),
        ("positive_count", ctypes.c_int),
        ("negative_count", ctypes.c_int),
        ("zero_count", ctypes.c_int),
        ("input_asymmetry_fro_rel", ctypes.c_double),
        ("jacobi_off_norm", ctypes.c_double),
        ("max_abs_eigenvalue", ctypes.c_double),
        ("min_eigenvalue", ctypes.c_double),
        ("max_eigenvalue", ctypes.c_double),
        ("min_positive_eigenvalue", ctypes.c_double),
        ("condition_number", ctypes.c_double),
        ("residual_max_abs", ctypes.c_double),
        ("residual_fro", ctypes.c_double),
        ("residual_relative_fro", ctypes.c_double),
        ("reconstruction_max_abs", ctypes.c_double),
        ("reconstruction_fro", ctypes.c_double),
        ("output_symmetry_max_abs", ctypes.c_double),
        ("gradient_symmetry_max_abs", ctypes.c_double),
        ("native_scratch_bytes", ctypes.c_double),
        ("elapsed_seconds", ctypes.c_double),
    ]


@dataclass(frozen=True)
class NativeStats:
    n: int
    policy: int
    symmetrize: int
    compute_gradient: int
    jacobi_sweeps: int
    positive_count: int
    negative_count: int
    zero_count: int
    input_asymmetry_fro_rel: float
    jacobi_off_norm: float
    max_abs_eigenvalue: float
    min_eigenvalue: float
    max_eigenvalue: float
    min_positive_eigenvalue: float
    condition_number: float
    residual_max_abs: float
    residual_fro: float
    residual_relative_fro: float
    reconstruction_max_abs: float
    reconstruction_fro: float
    output_symmetry_max_abs: float
    gradient_symmetry_max_abs: float
    native_scratch_bytes: float
    elapsed_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _source() -> Path:
    return _root() / "native" / "misqrt.cpp"


def _library_candidates() -> list[Path]:
    env = os.environ.get("MINV_SQRT_LIBRARY")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            _root() / "build" / "libmisqrt.so",
            _root() / "build" / "libmisqrt.dylib",
            _root() / "build" / "misqrt.dll",
        ]
    )
    return candidates


def _compile(source: Path, target: Path) -> None:
    compiler = os.environ.get("CXX", "c++")
    target.parent.mkdir(parents=True, exist_ok=True)
    tempdir = _root() / ".tmpbuild"
    tempdir.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        str(source),
        "-o",
        str(target),
        "-lm",
    ]
    env = dict(os.environ)
    env["TMPDIR"] = str(tempdir)
    completed = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    if completed.returncode != 0:
        raise MisqrtError(
            "native misqrt compilation failed: "
            + (completed.stderr.strip() or completed.stdout.strip() or f"exit {completed.returncode}")
        )


def load_library() -> ctypes.CDLL:
    global _LIBRARY, _LIBRARY_PATH
    with _LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        last_error: Exception | None = None
        wanted = _library_candidates()
        target = wanted[0] if os.environ.get("MINV_SQRT_LIBRARY") else wanted[0]
        if target.exists():
            try:
                library = ctypes.CDLL(str(target))
                _configure(library)
                _LIBRARY = library
                _LIBRARY_PATH = target
                return library
            except OSError as exc:
                last_error = exc
        source = _source()
        if source.exists():
            _compile(source, target)
            library = ctypes.CDLL(str(target))
            _configure(library)
            _LIBRARY = library
            _LIBRARY_PATH = target
            return library
        raise MisqrtError(f"native library is unavailable: {last_error}")


def _configure(library: ctypes.CDLL) -> None:
    library.misqrt_transform.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_Stats),
    ]
    library.misqrt_transform.restype = ctypes.c_int
    library.misqrt_last_eigenvectors.restype = ctypes.POINTER(ctypes.c_double)
    library.misqrt_last_eigenvectors.argtypes = []
    library.misqrt_last_residual.restype = ctypes.POINTER(ctypes.c_double)
    library.misqrt_last_residual.argtypes = []


def native_available() -> bool:
    try:
        load_library()
        return True
    except (MisqrtError, OSError):
        return False


def _policy_code(policy: Any) -> int:
    resolved = normalize_policy(policy)
    if resolved in (Policy.CLAMP, Policy.REGULARIZE):
        return 1
    if resolved is Policy.PSEUDO:
        return 2
    if resolved is Policy.RAISE:
        return 3
    return 0


def native_transform(
    matrix: Any,
    upstream: Any = None,
    *,
    policy: Any = Policy.STRICT,
    symmetrize: bool = True,
    compute_gradient: bool = True,
) -> dict[str, Any]:
    array = as_square_matrix(matrix)
    n = array.shape[0]
    if upstream is None:
        upstream_array = None
    else:
        upstream_array = as_square_matrix(upstream, name="upstream")
        if upstream_array.shape != array.shape:
            raise MisqrtError("upstream gradient shape differs from the matrix")
    output = np.empty((n, n), dtype=np.float64)
    gradient = (
        np.empty((n, n), dtype=np.float64)
        if compute_gradient
        else np.zeros((n, n), dtype=np.float64)
    )
    eigenvalues = np.empty(n, dtype=np.float64)
    stats = _Stats()
    library = load_library()
    matrix_pointer = array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    upstream_pointer = (
        None
        if upstream_array is None
        else upstream_array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    output_pointer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    gradient_pointer = gradient.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    eigenvalue_pointer = eigenvalues.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    code = library.misqrt_transform(
        matrix_pointer,
        n,
        _policy_code(policy),
        int(bool(symmetrize)),
        int(bool(compute_gradient)),
        upstream_pointer,
        output_pointer,
        gradient_pointer,
        eigenvalue_pointer,
        ctypes.byref(stats),
    )
    vector_pointer = library.misqrt_last_eigenvectors()
    eigenvectors = np.empty((n, n), dtype=np.float64)
    residual = np.empty((n, n), dtype=np.float64)
    if n and vector_pointer:
        ctypes.memmove(
            eigenvectors.ctypes.data,
            vector_pointer,
            n * n * ctypes.sizeof(ctypes.c_double),
        )
    residual_pointer = library.misqrt_last_residual()
    if n and residual_pointer:
        ctypes.memmove(
            residual.ctypes.data,
            residual_pointer,
            n * n * ctypes.sizeof(ctypes.c_double),
        )
    if upstream_array is not None and code == 0:
        from .numerics import backward_from_decomposition

        gradient[:] = backward_from_decomposition(
            eigenvalues,
            eigenvectors,
            upstream_array,
            positive_mask=eigenvalues > 0.0,
        )
    fields = {name: getattr(stats, name) for name, _ in _Stats._fields_}
    return {
        "code": int(code),
        "transform": output,
        "gradient": gradient,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "residual": residual,
        "stats": NativeStats(**fields),
        "matrix": array,
        "upstream": upstream_array,
    }


def library_path() -> str | None:
    try:
        load_library()
    except (MisqrtError, OSError):
        return None
    return None if _LIBRARY_PATH is None else str(_LIBRARY_PATH)

