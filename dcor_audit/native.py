"""ctypes loader and build helper for the streaming C++ distance kernel."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
SOURCE_PATH = PROJECT_ROOT / "cpp" / "dcor_core.cpp"
LIBRARY_PATH = PACKAGE_DIR / "native" / "libdcor_audit.so"

_STATS_COUNT = 11
_ERROR_SIZE = 512
_lib: ctypes.CDLL | None = None


class NativeBuildError(RuntimeError):
    """Raised when the optional native kernel cannot be built."""


def build_native(library_path: Path | str = LIBRARY_PATH) -> Path:
    """Compile the C++17 kernel. The build is deterministic and dependency-free."""
    library_path = Path(library_path)
    library_path.parent.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise NativeBuildError("g++ or clang++ is required to build the native kernel")

    cmd = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-pthread",
        "-Wall",
        "-Wextra",
        str(SOURCE_PATH),
        "-o",
        str(library_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise NativeBuildError(
            f"native build failed ({completed.returncode}):\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return library_path


def load_library(build_if_missing: bool = True) -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    if not LIBRARY_PATH.exists() and build_if_missing:
        build_native()
    if not LIBRARY_PATH.exists():
        raise NativeBuildError(f"native library is missing: {LIBRARY_PATH}")

    lib = ctypes.CDLL(str(LIBRARY_PATH))
    lib.dcor_compute.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.dcor_compute.restype = ctypes.c_int
    lib.dcor_native_version.argtypes = []
    lib.dcor_native_version.restype = ctypes.c_int
    _lib = lib
    return lib


def _as_c_double_array(values: Sequence[float]) -> tuple[ctypes.Array, int]:
    array = (ctypes.c_double * len(values))()
    for index, value in enumerate(values):
        array[index] = float(value)
    return array, len(values)


def compute_native(
    x_flat: Sequence[float],
    n: int,
    x_dim: int,
    y_flat: Sequence[float],
    y_dim: int,
    threads: int = 0,
) -> dict[str, float | int | str]:
    """Run the C++ kernel and return the numeric statistics dictionary."""
    lib = load_library()
    x_array, x_count = _as_c_double_array(x_flat)
    y_array, y_count = _as_c_double_array(y_flat)
    if x_count != n * x_dim or y_count != n * y_dim:
        raise ValueError("flat matrix length does not match n and dimensions")

    stats = (ctypes.c_double * _STATS_COUNT)()
    error = ctypes.create_string_buffer(_ERROR_SIZE)
    status = lib.dcor_compute(
        ctypes.cast(x_array, ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_int(x_dim),
        ctypes.cast(y_array, ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(y_dim),
        ctypes.c_int(threads),
        stats,
        error,
        ctypes.c_int(_ERROR_SIZE),
    )
    message = error.value.decode("utf-8", "replace")
    result = {
        "status_code": int(status),
        "value": float(stats[0]),
        "squared": float(stats[1]),
        "cross_sum": float(stats[2]),
        "x_self_sum": float(stats[3]),
        "y_self_sum": float(stats[4]),
        "x_distance_total": float(stats[5]),
        "y_distance_total": float(stats[6]),
        "ordered_pairs": int(stats[7]),
        "unordered_pairs": int(stats[8]),
        "threads": int(stats[10]),
        "error": message,
        "backend": "cpp-streaming-long-accum",
    }
    if status == 6:
        raise ValueError(f"native distance correlation failed: {message}")
    return result
