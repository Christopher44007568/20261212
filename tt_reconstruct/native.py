"""ctypes binding for the bundled C11 Tensor Train kernel."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import array

from .tensor import Tensor, product

NATIVE_DIR = Path(__file__).resolve().parent / "native"
SOURCE_PATH = NATIVE_DIR / "tt_core.c"
LIBRARY_PATH = NATIVE_DIR / "libttcore.so"


class NativeKernelError(RuntimeError):
    pass


def _build_library() -> bool:
    compiler = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        return False
    command = [
        compiler,
        "-std=c11",
        "-O3",
        "-shared",
        "-fPIC",
        str(SOURCE_PATH),
        "-o",
        str(LIBRARY_PATH),
        "-lm",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and LIBRARY_PATH.exists()


def load_kernel() -> ctypes.CDLL | None:
    if os.environ.get("TT_RECON_NO_NATIVE", "") == "1":
        return None
    try:
        if not LIBRARY_PATH.exists() or (
            SOURCE_PATH.exists() and SOURCE_PATH.stat().st_mtime > LIBRARY_PATH.stat().st_mtime
        ):
            if not _build_library():
                return None
        library = ctypes.CDLL(str(LIBRARY_PATH))
    except OSError:
        return None

    library.tt_reconstruct.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    library.tt_reconstruct.restype = ctypes.c_int

    library.tt_gradients.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    library.tt_gradients.restype = ctypes.c_int

    library.tt_assemble_core.argtypes = [
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.tt_assemble_core.restype = ctypes.c_int

    library.tt_scan_finite.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_longlong),
    ]
    library.tt_scan_finite.restype = ctypes.c_int
    return library


KERNEL = load_kernel()
NATIVE_AVAILABLE = KERNEL is not None


def _double_buffer(tensor: Tensor) -> ctypes.Array:
    return (ctypes.c_double * tensor.size).from_buffer(tensor.data)


def _pointer_array(buffers: Sequence[ctypes.Array | None]) -> ctypes.Array:
    pointers = (ctypes.POINTER(ctypes.c_double) * len(buffers))()
    for index, buffer in enumerate(buffers):
        if buffer is None:
            pointers[index] = None
        else:
            pointers[index] = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_double))
    return pointers


def _dim_array(values: Sequence[int]) -> ctypes.Array:
    return (ctypes.c_longlong * len(values))(*(int(value) for value in values))


def reconstruct_native(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor],
    *,
    isolate_nonfinite: bool,
) -> tuple[Tensor, int]:
    assert KERNEL is not None
    element_count = product(dims)
    output_data = array.array("d", [0.0]) * element_count
    output_buffer = (ctypes.c_double * max(1, element_count))()
    if element_count:
        output_buffer = _double_buffer(Tensor(output_data, dims))

    core_buffers = [_double_buffer(core) for core in cores]
    core_pointers = _pointer_array(core_buffers)
    dims_array = _dim_array(dims)
    ranks_array = _dim_array(ranks)
    work_bytes = ctypes.c_ulonglong(0)

    status = KERNEL.tt_reconstruct(
        len(dims),
        dims_array,
        ranks_array,
        core_pointers,
        1 if isolate_nonfinite else 0,
        output_buffer,
        ctypes.byref(work_bytes),
    )
    if status != 0:
        raise NativeKernelError(f"tt_reconstruct failed with status {status}")
    return Tensor(output_data, dims), int(work_bytes.value)


def gradients_native(
    dims: Sequence[int],
    ranks: Sequence[int],
    cores: Sequence[Tensor],
    upstream: Tensor,
    *,
    isolate_nonfinite: bool,
) -> tuple[list[Tensor], int]:
    assert KERNEL is not None
    gradient_tensors = [Tensor(array.array("d", [0.0]) * core.size, core.shape)
                       for core in cores]
    gradient_buffers = [_double_buffer(gradient) for gradient in gradient_tensors]
    gradient_pointers = _pointer_array(gradient_buffers)

    upstream_buffer = _double_buffer(upstream) if upstream.size else (
        ctypes.c_double * 1
    )()
    core_buffers = [_double_buffer(core) for core in cores]
    core_pointers = _pointer_array(core_buffers)
    work_bytes = ctypes.c_ulonglong(0)

    status = KERNEL.tt_gradients(
        len(dims),
        _dim_array(dims),
        _dim_array(ranks),
        core_pointers,
        upstream_buffer,
        1 if isolate_nonfinite else 0,
        gradient_pointers,
        ctypes.byref(work_bytes),
    )
    if status != 0:
        raise NativeKernelError(f"tt_gradients failed with status {status}")
    return gradient_tensors, int(work_bytes.value)


def assemble_core_native(
    left_rank: int,
    dimension: int,
    right_rank: int,
    fragments: Sequence[Tensor],
    starts: Sequence[int],
    lengths: Sequence[int],
) -> Tensor:
    assert KERNEL is not None
    output_shape = (left_rank, dimension, right_rank)
    output = Tensor(array.array("d", [0.0]) * product(output_shape), output_shape)
    output_buffer = _double_buffer(output)
    source_buffers = [_double_buffer(fragment) if fragment.size else None
                      for fragment in fragments]
    source_pointers = _pointer_array(source_buffers)

    status = KERNEL.tt_assemble_core(
        left_rank,
        dimension,
        right_rank,
        len(fragments),
        _dim_array(starts),
        _dim_array(lengths),
        source_pointers,
        output_buffer,
    )
    if status != 0:
        raise NativeKernelError(f"tt_assemble_core failed with status {status}")
    return output


def scan_finite_native(tensor: Tensor) -> dict[str, int | float]:
    assert KERNEL is not None
    buffer = _double_buffer(tensor) if tensor.size else (ctypes.c_double * 1)()
    nan_count = ctypes.c_longlong()
    inf_count = ctypes.c_longlong()
    max_abs = ctypes.c_double()
    first_bad = ctypes.c_longlong(-1)
    status = KERNEL.tt_scan_finite(
        buffer,
        tensor.size,
        ctypes.byref(nan_count),
        ctypes.byref(inf_count),
        ctypes.byref(max_abs),
        ctypes.byref(first_bad),
    )
    if status != 0:
        raise NativeKernelError(f"tt_scan_finite failed with status {status}")
    return {
        "nan_count": nan_count.value,
        "inf_count": inf_count.value,
        "max_abs": max_abs.value,
        "first_bad_index": first_bad.value,
    }
