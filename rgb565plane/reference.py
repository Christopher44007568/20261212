"""Pure-Python oracle and naive per-pixel baseline.

This module intentionally uses explicit per-pixel loops.  It is the reference
for differential tests and the performance baseline required by the task.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

from .model import (
    ALPHA_POLARITY_TRANSPARENT_ONE,
    ALPHA_LAYOUT_ROW_MSB,
    Frame,
    PackedFrame,
    WritableInterval,
    WritableRowInterval,
)


def row_alpha_bytes(width: int) -> int:
    return (width + 7) // 8


def build_writable_interval(width: int, height: int,
                           layout: str = ALPHA_LAYOUT_ROW_MSB) -> WritableInterval:
    if layout != ALPHA_LAYOUT_ROW_MSB:
        raise ValueError(f"unsupported alpha layout: {layout}")

    row_bytes = row_alpha_bytes(width)
    padding = row_bytes * 8 - width
    rows: list[WritableRowInterval] = []
    for y in range(height):
        pixel_start = y * width
        byte_start = y * row_bytes
        rows.append(
            WritableRowInterval(
                row=y,
                pixel_start=pixel_start,
                pixel_end_exclusive=pixel_start + width,
                x_start=0,
                x_end_exclusive=width,
                alpha_byte_start=byte_start,
                alpha_byte_end_exclusive=byte_start + row_bytes,
                valid_bit_count=width,
                padding_bit_count=padding,
            )
        )

    return WritableInterval(
        width=width,
        height=height,
        pixel_count=width * height,
        color_byte_start=0,
        color_byte_end_exclusive=width * height * 2,
        alpha_bit_start=0,
        alpha_bit_end_exclusive=width * height,
        alpha_byte_start=0,
        alpha_byte_end_exclusive=height * row_bytes,
        alpha_row_bytes=row_bytes,
        alpha_padding_bits_per_row=padding,
        layout=layout,
        rows=tuple(rows),
    )


def rgb565_word(red: int, green: int, blue: int) -> int:
    red5 = red >> 3
    green6 = green >> 2
    blue5 = blue >> 3
    return (red5 << 11) | (green6 << 5) | blue5


def expand_rgb565(word: int) -> tuple[int, int, int, int, int, int]:
    red5 = (word >> 11) & 0x1F
    green6 = (word >> 5) & 0x3F
    blue5 = word & 0x1F
    red = (red5 << 3) | (red5 >> 2)
    green = (green6 << 2) | (green6 >> 4)
    blue = (blue5 << 3) | (blue5 >> 2)
    return red, green, blue, red5, green6, blue5


def alpha_bit_for(source_alpha: int, threshold: int) -> int:
    return 1 if source_alpha < threshold else 0


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_frame_naive(frame: Frame, frame_index: int = 0) -> PackedFrame:
    """Pack one RGBA frame with the explicit naive per-pixel implementation."""
    width = frame.width
    height = frame.height
    pixel_count = frame.pixel_count
    row_bytes = row_alpha_bytes(width)

    color = bytearray(pixel_count * 2)
    alpha = bytearray(height * row_bytes)
    rgba = frame.rgba

    for y in range(height):
        source_row = y * width * 4
        color_row = y * width * 2
        alpha_row = y * row_bytes
        for x in range(width):
            pixel = y * width + x
            source = source_row + x * 4
            red = rgba[source]
            green = rgba[source + 1]
            blue = rgba[source + 2]
            source_alpha = rgba[source + 3]

            word = rgb565_word(red, green, blue)
            color_offset = color_row + x * 2
            color[color_offset] = word & 0xFF
            color[color_offset + 1] = word >> 8

            if alpha_bit_for(source_alpha, frame.alpha_threshold):
                alpha[alpha_row + (x >> 3)] |= 1 << (7 - (x & 7))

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
        source_sha256=sha256_hex(rgba),
        backend="python-reference",
    )


def validate_packed(packed: PackedFrame) -> None:
    expected_color = packed.width * packed.height * 2
    expected_alpha = packed.height * row_alpha_bytes(packed.width)
    if len(packed.color) < expected_color:
        from .errors import FrameDecodeError

        raise FrameDecodeError(
            "color_plane_truncated",
            "RGB565 color plane is shorter than width * height * 2",
            frame_id=packed.frame_id,
            frame_index=packed.frame_index,
            details={
                "expected_bytes": expected_color,
                "actual_bytes": len(packed.color),
            },
        )
    if len(packed.alpha) < expected_alpha:
        from .errors import FrameDecodeError

        raise FrameDecodeError(
            "alpha_plane_truncated",
            "A1 alpha plane is shorter than height * ceil(width / 8)",
            frame_id=packed.frame_id,
            frame_index=packed.frame_index,
            details={
                "expected_bytes": expected_alpha,
                "actual_bytes": len(packed.alpha),
                "width": packed.width,
                "height": packed.height,
            },
        )
    if packed.alpha_layout != ALPHA_LAYOUT_ROW_MSB:
        from .errors import FrameDecodeError

        raise FrameDecodeError(
            "unsupported_alpha_layout",
            f"unsupported alpha layout {packed.alpha_layout!r}",
            frame_id=packed.frame_id,
            frame_index=packed.frame_index,
        )
    if packed.alpha_polarity != ALPHA_POLARITY_TRANSPARENT_ONE:
        from .errors import FrameDecodeError

        raise FrameDecodeError(
            "unsupported_alpha_polarity",
            f"unsupported alpha polarity {packed.alpha_polarity!r}",
            frame_id=packed.frame_id,
            frame_index=packed.frame_index,
        )


def restore_frame_naive(packed: PackedFrame) -> bytes:
    """Restore expanded RGB565 channels and binary alpha to RGBA8888."""
    validate_packed(packed)
    width = packed.width
    height = packed.height
    row_bytes = row_alpha_bytes(width)
    output = bytearray(width * height * 4)

    for y in range(height):
        color_row = y * width * 2
        alpha_row = y * row_bytes
        output_row = y * width * 4
        for x in range(width):
            color_offset = color_row + x * 2
            word = packed.color[color_offset] | (packed.color[color_offset + 1] << 8)
            red, green, blue, _, _, _ = expand_rgb565(word)
            alpha_bit = (packed.alpha[alpha_row + (x >> 3)] >> (7 - (x & 7))) & 1
            alpha = 0 if alpha_bit else 255

            output_offset = output_row + x * 4
            output[output_offset] = red
            output[output_offset + 1] = green
            output[output_offset + 2] = blue
            output[output_offset + 3] = alpha

    return bytes(output)


def edge_role(x: int, y: int, width: int, height: int) -> str:
    if x == 0 and y == 0:
        return "top-left"
    if x == width - 1 and y == 0:
        return "top-right"
    if x == 0 and y == height - 1:
        return "bottom-left"
    if x == width - 1 and y == height - 1:
        return "bottom-right"
    if y == 0:
        return "top-edge"
    if y == height - 1:
        return "bottom-edge"
    if x == 0:
        return "left-edge"
    if x == width - 1:
        return "right-edge"
    return "interior"


def iter_pixel_records(packed: PackedFrame,
                       batch_id: str | None = None) -> Iterator[dict[str, Any]]:
    """Yield one required per-pixel diagnostic record in pixel order."""
    validate_packed(packed)
    width = packed.width
    height = packed.height
    row_bytes = row_alpha_bytes(width)
    interval = packed.writable_interval or build_writable_interval(width, height)

    for index in range(width * height):
        y, x = divmod(index, width)
        color_offset = index * 2
        word = packed.color[color_offset] | (packed.color[color_offset + 1] << 8)
        red, green, blue, red5, green6, blue5 = expand_rgb565(word)
        alpha_byte = packed.alpha[y * row_bytes + (x >> 3)]
        alpha_bit = (alpha_byte >> (7 - (x & 7))) & 1
        transparent = bool(alpha_bit)
        row_interval = interval.rows[y]

        yield {
            "batch_id": batch_id,
            "frame_id": packed.frame_id,
            "frame_index": packed.frame_index,
            "pixel_index": index,
            "x": x,
            "y": y,
            "red": red,
            "green": green,
            "blue": blue,
            "rgb565": word,
            "red5": red5,
            "green6": green6,
            "blue5": blue5,
            "alpha_bit": alpha_bit,
            "transparent": transparent,
            "alpha": 0 if transparent else 255,
            "writable": True,
            "writable_interval": interval.to_dict(),
            "row_writable_interval": row_interval.to_dict(),
            "edge": {
                "left": x == 0,
                "right": x == width - 1,
                "top": y == 0,
                "bottom": y == height - 1,
                "role": edge_role(x, y, width, height),
            },
            "error": None,
        }
