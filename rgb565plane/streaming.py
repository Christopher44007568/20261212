"""Row-streaming file pipelines with O(width) scratch memory."""

from __future__ import annotations

import ctypes
from pathlib import Path

from . import native
from .reference import row_alpha_bytes


def _row_functions():
    library = native.load_library()
    uint8_pointer = ctypes.POINTER(ctypes.c_uint8)
    library.r565ap_pack_row.argtypes = [
        uint8_pointer,
        ctypes.c_uint32,
        uint8_pointer,
        uint8_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    library.r565ap_pack_row.restype = ctypes.c_int
    library.r565ap_restore_row.argtypes = [
        uint8_pointer,
        uint8_pointer,
        ctypes.c_uint32,
        ctypes.c_uint32,
        uint8_pointer,
        ctypes.c_int,
    ]
    library.r565ap_restore_row.restype = ctypes.c_int
    return library


def pack_rgba_file(
    input_path: str | Path,
    color_path: str | Path,
    alpha_path: str | Path,
    width: int,
    height: int,
    alpha_threshold: int = 128,
) -> dict[str, int]:
    library = _row_functions()
    row_bytes = row_alpha_bytes(width)
    rgba_row = bytearray(width * 4)
    color_row = bytearray(width * 2)
    alpha_row = bytearray(row_bytes)

    with (
        Path(input_path).open("rb") as source,
        Path(color_path).open("wb") as color_out,
        Path(alpha_path).open("wb") as alpha_out,
    ):
        for _ in range(height):
            chunk = source.read(width * 4)
            if len(chunk) != width * 4:
                raise EOFError("input RGBA file ended before a complete row")
            source_array = (ctypes.c_uint8 * len(chunk)).from_buffer_copy(chunk)
            color_array = (ctypes.c_uint8 * len(color_row)).from_buffer(color_row)
            alpha_array = (ctypes.c_uint8 * len(alpha_row)).from_buffer(alpha_row)
            rc = library.r565ap_pack_row(
                source_array,
                width,
                color_array,
                alpha_array,
                row_bytes,
                alpha_threshold,
            )
            if rc != 0:
                raise RuntimeError(f"pack_row failed with code {rc}")
            color_out.write(color_row)
            alpha_out.write(alpha_row)

    return {"rows": height, "width": width, "height": height, "alpha_row_bytes": row_bytes}


def restore_rgba_file(
    color_path: str | Path,
    alpha_path: str | Path,
    output_path: str | Path,
    width: int,
    height: int,
) -> dict[str, int]:
    library = _row_functions()
    row_bytes = row_alpha_bytes(width)
    color_row = bytearray(width * 2)
    alpha_row = bytearray(row_bytes)
    rgba_row = bytearray(width * 4)

    with (
        Path(color_path).open("rb") as color_in,
        Path(alpha_path).open("rb") as alpha_in,
        Path(output_path).open("wb") as output,
    ):
        for _ in range(height):
            color_chunk = color_in.read(width * 2)
            alpha_chunk = alpha_in.read(row_bytes)
            if len(color_chunk) != width * 2 or len(alpha_chunk) != row_bytes:
                raise EOFError("packed plane ended before a complete row")
            color_array = (ctypes.c_uint8 * len(color_chunk)).from_buffer_copy(color_chunk)
            alpha_array = (ctypes.c_uint8 * len(alpha_chunk)).from_buffer_copy(alpha_chunk)
            output_array = (ctypes.c_uint8 * len(rgba_row)).from_buffer(rgba_row)
            rc = library.r565ap_restore_row(
                color_array,
                alpha_array,
                width,
                row_bytes,
                output_array,
                1,
            )
            if rc != 0:
                raise RuntimeError(f"restore_row failed with code {rc}")
            output.write(rgba_row)

    return {"rows": height, "width": width, "height": height, "alpha_row_bytes": row_bytes}


def streaming_scratch_bytes(width: int) -> int:
    return width * 4 + width * 2 + row_alpha_bytes(width) + 3 * 65_536
