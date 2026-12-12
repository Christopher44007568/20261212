"""ctypes binding for the bundled C11 class-sharded ArcFace kernel."""

from __future__ import annotations

import array
import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .errors import (
    LabelOutOfRangeError,
    NativeKernelError,
    NonFiniteInputError,
    ZeroNormError,
)


NATIVE_DIR = Path(__file__).resolve().parent / "native"
SOURCE_PATH = NATIVE_DIR / "arcface_core.c"
LIBRARY_PATH = NATIVE_DIR / "libarcface_core.so"


def _build_library(use_openmp: bool = True) -> bool:
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        return False
    base = [
        compiler,
        "-std=c11",
        "-O3",
        "-fPIC",
        "-shared",
        str(SOURCE_PATH),
        "-o",
        str(LIBRARY_PATH),
    ]
    variants = (["-fopenmp"], []) if use_openmp else ([],)
    for extra in variants:
        try:
            result = subprocess.run(
                base + extra + ["-lm"],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and LIBRARY_PATH.exists():
            return True
    return False


def load_kernel() -> ctypes.CDLL | None:
    if os.environ.get("ARCFACE_NO_NATIVE", "") == "1":
        return None
    try:
        stale = LIBRARY_PATH.exists() and SOURCE_PATH.exists() and (
            SOURCE_PATH.stat().st_mtime > LIBRARY_PATH.stat().st_mtime
        )
        if not LIBRARY_PATH.exists() or stale:
            if not _build_library():
                return None
        try:
            library = ctypes.CDLL(str(LIBRARY_PATH))
        except OSError:
            if not _build_library(use_openmp=False):
                return None
            library = ctypes.CDLL(str(LIBRARY_PATH))
    except OSError:
        return None

    library.af_row_norms.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_double),
    ]
    library.af_row_norms.restype = ctypes.c_int

    library.af_compute.argtypes = [
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    library.af_compute.restype = ctypes.c_int
    return library


KERNEL = load_kernel()
NATIVE_AVAILABLE = KERNEL is not None


def _buffer(values: array.array, size: int) -> ctypes.Array | None:
    if size == 0:
        return None
    if len(values) < size:
        raise ValueError("array is shorter than the declared size")
    return (ctypes.c_double * size).from_buffer(values)


def _double_pointer_array(
    values: Sequence[array.array],
) -> tuple[ctypes.Array, list[ctypes.Array]]:
    pointers = (ctypes.POINTER(ctypes.c_double) * len(values))()
    keepalive: list[ctypes.Array] = []
    for index, value in enumerate(values):
        if len(value) == 0:
            pointers[index] = ctypes.cast(None, ctypes.POINTER(ctypes.c_double))
            continue
        buffer = (ctypes.c_double * len(value)).from_buffer(value)
        keepalive.append(buffer)
        pointers[index] = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_double))
    return pointers, keepalive


def row_norms(weights: array.array, rows: int, dim: int) -> array.array:
    if not NATIVE_AVAILABLE:
        raise RuntimeError("native kernel is unavailable")
    result = array.array("d", [0.0]) * rows
    weight_buffer = _buffer(weights, rows * dim)
    norm_buffer = _buffer(result, rows)
    assert KERNEL is not None
    status = KERNEL.af_row_norms(weight_buffer, rows, dim, norm_buffer)
    if status == 3:
        raise NonFiniteInputError("class weights contain NaN or infinity")
    if status == 4:
        raise ZeroNormError("a class weight row has zero L2 norm")
    if status != 0:
        raise NativeKernelError(f"af_row_norms failed with status {status}")
    return result


@dataclass(slots=True)
class NativeOutput:
    target_angles: array.array
    target_cosines: array.array
    target_margin_cosines: array.array
    target_logits: array.array
    sample_losses: array.array
    grad_target_cosines: array.array
    grad_embeddings: array.array
    grad_weights_by_shard: tuple[array.array, ...]
    scratch_bytes: int
    threads: int


def compute_native(
    embeddings: array.array,
    dim: int,
    shard_weights: Sequence[array.array],
    shard_offsets: Sequence[int],
    row_norms_canonical: array.array,
    target_rows: array.array,
    *,
    scale: float,
    margin: float,
    eps: float,
    normalize: bool,
    easy_margin: bool,
    grad_scale: float,
    tile_samples: int,
    threads: int,
) -> NativeOutput:
    if not NATIVE_AVAILABLE:
        raise RuntimeError("native kernel is unavailable")
    assert KERNEL is not None
    rows = int(shard_offsets[-1])
    n = len(target_rows)
    target_angles = array.array("d", [0.0]) * n
    target_cosines = array.array("d", [0.0]) * n
    target_margin_cosines = array.array("d", [0.0]) * n
    target_logits = array.array("d", [0.0]) * n
    sample_losses = array.array("d", [0.0]) * n
    grad_target_cosines = array.array("d", [0.0]) * n
    grad_embeddings = array.array("d", [0.0]) * (n * dim)
    shard_sizes = [
        int(shard_offsets[index + 1] - shard_offsets[index])
        for index in range(len(shard_weights))
    ]
    grad_shards = tuple(
        array.array("d", [0.0]) * (size * dim) for size in shard_sizes
    )
    if n == 0:
        return NativeOutput(
            target_angles,
            target_cosines,
            target_margin_cosines,
            target_logits,
            sample_losses,
            grad_target_cosines,
            grad_embeddings,
            grad_shards,
            0,
            max(1, threads),
        )

    embedding_buffer = _buffer(embeddings, n * dim)
    offsets = (ctypes.c_longlong * len(shard_offsets))(*shard_offsets)
    weight_pointers, weight_keepalive = _double_pointer_array(shard_weights)
    grad_pointers, grad_keepalive = _double_pointer_array(grad_shards)
    norm_buffer = _buffer(row_norms_canonical, rows)
    target_buffer = (ctypes.c_longlong * n)(*target_rows)
    work_bytes = ctypes.c_ulonglong(0)
    status = KERNEL.af_compute(
        n,
        dim,
        len(shard_weights),
        embedding_buffer,
        offsets,
        weight_pointers,
        norm_buffer,
        target_buffer,
        float(scale),
        float(margin),
        float(eps),
        1 if normalize else 0,
        1 if easy_margin else 0,
        float(grad_scale),
        int(tile_samples),
        int(threads),
        _buffer(target_angles, n),
        _buffer(target_cosines, n),
        _buffer(target_margin_cosines, n),
        _buffer(target_logits, n),
        _buffer(sample_losses, n),
        _buffer(grad_target_cosines, n),
        _buffer(grad_embeddings, n * dim),
        grad_pointers,
        ctypes.byref(work_bytes),
    )
    del weight_keepalive, grad_keepalive
    if status == 3:
        raise NonFiniteInputError("embedding or cosine computation became non-finite")
    if status == 4:
        raise ZeroNormError("an embedding or class weight row has zero norm")
    if status == 5:
        raise LabelOutOfRangeError("target row is outside the canonical class rows")
    if status != 0:
        raise NativeKernelError(f"af_compute failed with status {status}")
    return NativeOutput(
        target_angles,
        target_cosines,
        target_margin_cosines,
        target_logits,
        sample_losses,
        grad_target_cosines,
        grad_embeddings,
        grad_shards,
        int(work_bytes.value),
        max(1, threads),
    )
