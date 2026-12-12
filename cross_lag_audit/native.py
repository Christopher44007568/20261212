"""ctypes loader and build helper for the C++ lag-scan kernel."""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .engine import NATIVE_STATE_NAMES, RawLagResult
from .errors import NativeKernelError
from .prepare import PreparedPair


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
SOURCE_PATH = PROJECT_ROOT / "cpp" / "lag_scan_core.cpp"
LIBRARY_PATH = PACKAGE_DIR / "native" / "libcross_lag.so"
ERROR_SIZE = 512

_lib: ctypes.CDLL | None = None


def build_native(library_path: Path | str = LIBRARY_PATH) -> Path:
    library_path = Path(library_path)
    library_path.parent.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise NativeKernelError("g++ or clang++ is required to build the native kernel")

    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        str(SOURCE_PATH),
        "-o",
        str(library_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise NativeKernelError(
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
        raise NativeKernelError(f"native library is missing: {LIBRARY_PATH}")

    library = ctypes.CDLL(str(LIBRARY_PATH))
    library.lag_scan_scan.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_int,
    ]
    library.lag_scan_scan.restype = ctypes.c_int
    library.lag_scan_native_version.argtypes = []
    library.lag_scan_native_version.restype = ctypes.c_int
    _lib = library
    return library


def _pointer_array(values: list[Any], ctype: type[ctypes._SimpleCData]) -> Any:
    array_type = ctype * len(values)
    return array_type(*values)


def run_native_kernel(
    pair: PreparedPair,
    *,
    lag_min: int,
    lag_max: int,
    duplicate_policy: str,
) -> list[RawLagResult]:
    library = load_library()
    left = pair.left
    right = pair.right
    lag_count = lag_max - lag_min + 1
    if lag_count <= 0:
        raise ValueError("lag range must contain at least one lag")

    policy_code = 0 if duplicate_policy == "ordered_occurrence" else 1

    x_time = _pointer_array(left.time_keys, ctypes.c_int64)
    x_value = _pointer_array(left.values, ctypes.c_double)
    x_rank = _pointer_array(left.ranks, ctypes.c_int32)
    x_valid = _pointer_array(left.valid, ctypes.c_ubyte)
    y_time = _pointer_array(right.time_keys, ctypes.c_int64)
    y_value = _pointer_array(right.values, ctypes.c_double)
    y_rank = _pointer_array(right.ranks, ctypes.c_int32)
    y_valid = _pointer_array(right.valid, ctypes.c_ubyte)

    coefficients = (ctypes.c_double * lag_count)()
    counts = (ctypes.c_int64 * lag_count)()
    states = (ctypes.c_int * lag_count)()
    x_index_min = (ctypes.c_int64 * lag_count)()
    x_index_max = (ctypes.c_int64 * lag_count)()
    y_index_min = (ctypes.c_int64 * lag_count)()
    y_index_max = (ctypes.c_int64 * lag_count)()
    x_time_min = (ctypes.c_int64 * lag_count)()
    x_time_max = (ctypes.c_int64 * lag_count)()
    y_time_min = (ctypes.c_int64 * lag_count)()
    y_time_max = (ctypes.c_int64 * lag_count)()
    matched_points = (ctypes.c_int64 * lag_count)()
    aligned_pair_total = ctypes.c_int64(0)
    error = ctypes.create_string_buffer(ERROR_SIZE)

    status = library.lag_scan_scan(
        ctypes.cast(x_time, ctypes.POINTER(ctypes.c_int64)),
        ctypes.cast(x_value, ctypes.POINTER(ctypes.c_double)),
        ctypes.cast(x_rank, ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(x_valid, ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_int(len(left.values)),
        ctypes.cast(y_time, ctypes.POINTER(ctypes.c_int64)),
        ctypes.cast(y_value, ctypes.POINTER(ctypes.c_double)),
        ctypes.cast(y_rank, ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(y_valid, ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_int(len(right.values)),
        ctypes.c_int64(lag_min),
        ctypes.c_int64(lag_max),
        ctypes.c_int(policy_code),
        coefficients,
        counts,
        states,
        x_index_min,
        x_index_max,
        y_index_min,
        y_index_max,
        x_time_min,
        x_time_max,
        y_time_min,
        y_time_max,
        matched_points,
        ctypes.byref(aligned_pair_total),
        error,
        ctypes.c_int(ERROR_SIZE),
    )
    if status != 0:
        message = error.value.decode("utf-8", "replace") or f"native status {status}"
        raise NativeKernelError(message)

    results: list[RawLagResult] = []
    for offset in range(lag_count):
        state_code = int(states[offset])
        coefficient = float(coefficients[offset])
        if not math.isfinite(coefficient):
            coefficient = None
        results.append(
            RawLagResult(
                lag=lag_min + offset,
                coefficient=coefficient,
                overlap_count=int(counts[offset]),
                matched_time_point_count=int(matched_points[offset]),
                state=NATIVE_STATE_NAMES.get(state_code, f"native_state_{state_code}"),
                x_index_min=_optional_int(x_index_min[offset]),
                x_index_max=_optional_int(x_index_max[offset]),
                y_index_min=_optional_int(y_index_min[offset]),
                y_index_max=_optional_int(y_index_max[offset]),
                x_time_min=_optional_int(x_time_min[offset]),
                x_time_max=_optional_int(x_time_max[offset]),
                y_time_min=_optional_int(y_time_min[offset]),
                y_time_max=_optional_int(y_time_max[offset]),
            )
        )
    return results


def _optional_int(value: int) -> int | None:
    return None if value == -(1 << 63) else int(value)


def native_version() -> int:
    return int(load_library().lag_scan_native_version())
