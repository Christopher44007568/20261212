"""High-level packing and restoration operations."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

from . import native
from .errors import FrameDecodeError
from .model import (
    ALPHA_LAYOUT_ROW_MSB,
    ALPHA_POLARITY_TRANSPARENT_ONE,
    Frame,
    PackedFrame,
)
from .reference import (
    build_writable_interval,
    pack_frame_naive,
    restore_frame_naive,
    sha256_hex,
    validate_packed,
)

NATIVE_BACKEND = "c11"
REFERENCE_BACKEND = "python-reference"


def native_available() -> bool:
    try:
        native.load_library()
    except Exception:
        return False
    return True


def ensure_native_library() -> None:
    native.build_library()
    native.load_library()


def _uint8_array(data: bytes | bytearray) -> ctypes.Array:
    return (ctypes.c_uint8 * len(data)).from_buffer_copy(bytes(data))


def pack_frame(frame: Frame, frame_index: int = 0, backend: str = "native") -> PackedFrame:
    """Pack one frame.

    ``backend`` is ``native`` (C11 kernel), ``reference`` (naive Python), or
    ``auto`` (native when available, otherwise the reference oracle).
    """
    if backend == "reference":
        return pack_frame_naive(frame, frame_index)

    use_native = backend == "native" or (backend == "auto" and native_available())
    if not use_native:
        if backend == "native":
            ensure_native_library()
        return pack_frame_naive(frame, frame_index)

    library = native.load_library()
    width = frame.width
    height = frame.height
    pixel_count = frame.pixel_count
    row_bytes = (width + 7) // 8
    color_size = pixel_count * 2
    alpha_size = height * row_bytes

    source = _uint8_array(frame.rgba)
    color = (ctypes.c_uint8 * color_size)()
    alpha = (ctypes.c_uint8 * alpha_size)()
    rc = library.r565ap_pack_rgba(
        source,
        pixel_count,
        color,
        color_size,
        alpha,
        alpha_size,
        width,
        height,
        frame.alpha_threshold,
        1,  # R565AP_LAYOUT_ROW_MSB
    )
    if rc != 0:
        raise FrameDecodeError(
            "native_pack_failed",
            f"C11 pack kernel returned {rc}",
            frame_id=frame.frame_id,
            frame_index=frame_index,
            details={"return_code": rc},
        )

    color_bytes = bytes(color)
    alpha_bytes = bytes(alpha)
    return PackedFrame(
        frame_id=frame.frame_id,
        frame_index=frame_index,
        width=width,
        height=height,
        color=color_bytes,
        alpha=alpha_bytes,
        alpha_layout=ALPHA_LAYOUT_ROW_MSB,
        alpha_polarity=ALPHA_POLARITY_TRANSPARENT_ONE,
        alpha_threshold=frame.alpha_threshold,
        writable_interval=build_writable_interval(width, height),
        color_sha256=sha256_hex(color_bytes),
        alpha_sha256=sha256_hex(alpha_bytes),
        source_sha256=sha256_hex(frame.rgba),
        backend=NATIVE_BACKEND,
    )


def pack_batch(frames: Sequence[Frame], backend: str = "native") -> list[PackedFrame]:
    """Pack an ordered batch without retaining any per-frame codec state."""
    return [pack_frame(frame, index, backend=backend) for index, frame in enumerate(frames)]


def restore_packed(packed: PackedFrame, backend: str = "native") -> bytes:
    """Restore one packed frame to expanded RGBA8888 bytes."""
    validate_packed(packed)

    if backend == "reference":
        return restore_frame_naive(packed)

    use_native = backend == "native" or (backend == "auto" and native_available())
    if not use_native:
        if backend == "native":
            ensure_native_library()
        return restore_frame_naive(packed)

    library = native.load_library()
    output_size = packed.width * packed.height * 4
    color = _uint8_array(packed.color)
    alpha = _uint8_array(packed.alpha)
    output = (ctypes.c_uint8 * output_size)()
    rc = library.r565ap_restore_rgba(
        color,
        len(packed.color),
        alpha,
        len(packed.alpha),
        output,
        output_size,
        packed.width,
        packed.height,
        1,  # R565AP_LAYOUT_ROW_MSB
        1,  # R565AP_POLARITY_TRANSPARENT_ONE
    )
    if rc != 0:
        raise FrameDecodeError(
            "native_restore_failed",
            f"C11 restore kernel returned {rc}",
            frame_id=packed.frame_id,
            frame_index=packed.frame_index,
            details={"return_code": rc},
        )
    return bytes(output)
