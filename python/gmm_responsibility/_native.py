"""ctypes bridge to the optional C++ numerical core."""

from __future__ import annotations

import ctypes
import os
from array import array
from pathlib import Path
from typing import Sequence

_LIB_ENV = "GMM_RESPONSIBILITY_LIB"
_lib = None
_load_attempted = False


def _candidate_paths() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get(_LIB_ENV)
    if override:
        candidates.append(Path(override))
    package_dir = Path(__file__).resolve().parent
    candidates.append(package_dir / "libgmm_core.so")
    root = package_dir.parent.parent
    candidates.extend(
        [
            root / "build" / "libgmm_core.so",
            root / "libgmm_core.so",
        ]
    )
    return candidates


def load_library():
    global _lib, _load_attempted
    if _load_attempted:
        return _lib
    _load_attempted = True
    for candidate in _candidate_paths():
        if not candidate.is_file():
            continue
        try:
            library = ctypes.CDLL(str(candidate))
        except OSError:
            continue
        library.gmm_e_step_c.restype = ctypes.c_int
        library.gmm_last_error.restype = ctypes.c_char_p
        library.gmm_e_step_c.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        _lib = library
        return library
    _load_attempted = False
    return None


def available() -> bool:
    return load_library() is not None


def _double_array(values: Sequence[float]) -> ctypes.Array:
    result = (ctypes.c_double * len(values))()
    for index, value in enumerate(values):
        result[index] = float(value)
    return result


def e_step(
    x_flat: Sequence[float],
    sample_ids: Sequence[str],
    component_ids: Sequence[str],
    weights: Sequence[float],
    means_flat: Sequence[float],
    covariances_flat: Sequence[float],
    n: int,
    d: int,
    k: int,
    covariance_floor: float,
) -> dict:
    library = load_library()
    if library is None:
        raise RuntimeError("native GMM core is not built")
    if len(x_flat) != n * d:
        raise ValueError("x_flat has the wrong length")
    if len(sample_ids) != n or len(component_ids) != k:
        raise ValueError("identity arrays have the wrong length")

    x_array = _double_array(x_flat)
    weights_array = _double_array(weights)
    means_array = _double_array(means_flat)
    covariances_array = _double_array(covariances_flat)
    sample_id_array = (ctypes.c_char_p * n)(
        *[str(value).encode("utf-8") for value in sample_ids]
    )
    component_id_array = (ctypes.c_char_p * k)(
        *[str(value).encode("utf-8") for value in component_ids]
    )
    responsibilities = (ctypes.c_double * (n * k))()
    assignments = (ctypes.c_uint32 * n)()
    stats_n = (ctypes.c_double * k)()
    stats_sum_x = (ctypes.c_double * (k * d))()
    stats_sum_xx = (ctypes.c_double * (k * d * d))()
    log_likelihood = ctypes.c_double()
    elapsed_seconds = ctypes.c_double()
    scratch_bytes = ctypes.c_uint64()

    code = library.gmm_e_step_c(
        n,
        d,
        k,
        x_array,
        sample_id_array,
        component_id_array,
        weights_array,
        means_array,
        covariances_array,
        covariance_floor,
        responsibilities,
        assignments,
        stats_n,
        stats_sum_x,
        stats_sum_xx,
        ctypes.byref(log_likelihood),
        ctypes.byref(elapsed_seconds),
        ctypes.byref(scratch_bytes),
    )
    if code != 0:
        message = library.gmm_last_error()
        text = message.decode("utf-8", "replace") if message else "native GMM failure"
        raise ValueError(text)

    return {
        "responsibilities": array("d", responsibilities[:]),
        "assignments": [int(value) for value in assignments],
        "stats_n": [float(value) for value in stats_n],
        "stats_sum_x": [float(value) for value in stats_sum_x],
        "stats_sum_xx": [float(value) for value in stats_sum_xx],
        "log_likelihood": float(log_likelihood.value),
        "elapsed_seconds": float(elapsed_seconds.value),
        "scratch_bytes": int(scratch_bytes.value),
    }
