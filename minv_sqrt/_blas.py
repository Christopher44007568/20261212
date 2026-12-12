"""Avoid OpenBLAS thread-pool overhead for the small dense matrices in scope."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

_APPLIED = False


def _loaded_openblas() -> list[Path]:
    paths: list[Path] = []
    maps = Path("/proc/self/maps")
    if maps.exists():
        try:
            for line in maps.read_text(errors="ignore").splitlines():
                lower = line.lower()
                if "openblas" not in lower or ".so" not in lower:
                    continue
                candidate = line.split(maxsplit=5)[-1]
                if candidate.startswith("/"):
                    path = Path(candidate)
                    if path not in paths:
                        paths.append(path)
        except OSError:
            pass
    return paths


def limit_blas_threads() -> int | None:
    """Set OpenBLAS threads once; return the applied count if available."""

    global _APPLIED
    if _APPLIED:
        return None
    _APPLIED = True
    try:
        requested = int(os.environ.get("MINV_SQRT_BLAS_THREADS", "1"))
    except ValueError:
        requested = 1
    if requested <= 0:
        return None
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        return None
    names = (
        "scipy_openblas_set_num_threads64_",
        "scipy_openblas_set_num_threads_64_",
        "scipy_openblas_set_num_threads",
        "openblas_set_num_threads64_",
        "openblas_set_num_threads",
    )
    for path in _loaded_openblas():
        try:
            library = ctypes.CDLL(str(path))
        except OSError:
            continue
        for name in names:
            try:
                function = getattr(library, name)
            except AttributeError:
                continue
            function.argtypes = [ctypes.c_int]
            function.restype = None
            function(requested)
            return requested
    return None

