"""Data contracts shared by the reference, native kernel, and CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import FrameValidationError

FORMAT_NAME = "rgb565-plane-batch"
FORMAT_VERSION = 1
COLOR_FORMAT = "R5G6B5_LITTLE_ENDIAN"
ALPHA_LAYOUT_ROW_MSB = "row_msb"
ALPHA_POLARITY_TRANSPARENT_ONE = "transparent_bit_one"
DEFAULT_ALPHA_THRESHOLD = 128

MAX_DIMENSION = 65_535


@dataclass(frozen=True)
class Frame:
    """One independent RGBA8888 frame.

    ``alpha_threshold`` uses ``alpha < threshold`` to set the transparent bit.
    The default 128 quantizes ordinary alpha to a binary marker.  Use 1 for
    exact alpha == 0 transparency.
    """

    frame_id: str
    width: int
    height: int
    rgba: bytes
    alpha_threshold: int = DEFAULT_ALPHA_THRESHOLD
    source_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise FrameValidationError("frame_id must be a non-empty string")
        if isinstance(self.width, bool) or not isinstance(self.width, int):
            raise FrameValidationError("width must be an integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int):
            raise FrameValidationError("height must be an integer")
        if not 1 <= self.width <= MAX_DIMENSION:
            raise FrameValidationError(
                "width is outside the supported range",
                details={"width": self.width, "minimum": 1, "maximum": MAX_DIMENSION},
            )
        if not 1 <= self.height <= MAX_DIMENSION:
            raise FrameValidationError(
                "height is outside the supported range",
                details={"height": self.height, "minimum": 1, "maximum": MAX_DIMENSION},
            )
        if not isinstance(self.alpha_threshold, int) or not 0 <= self.alpha_threshold <= 256:
            raise FrameValidationError(
                "alpha_threshold must be an integer in [0, 256]",
                details={"alpha_threshold": self.alpha_threshold},
            )
        if not isinstance(self.rgba, (bytes, bytearray, memoryview)):
            raise FrameValidationError("rgba must be bytes-like")
        rgba = bytes(self.rgba)
        expected = self.width * self.height * 4
        if len(rgba) != expected:
            raise FrameValidationError(
                "RGBA length does not match width * height * 4",
                details={
                    "frame_id": self.frame_id,
                    "width": self.width,
                    "height": self.height,
                    "expected_bytes": expected,
                    "actual_bytes": len(rgba),
                },
            )
        object.__setattr__(self, "rgba", rgba)

    @property
    def pixel_count(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class WritableRowInterval:
    row: int
    pixel_start: int
    pixel_end_exclusive: int
    x_start: int
    x_end_exclusive: int
    alpha_byte_start: int
    alpha_byte_end_exclusive: int
    valid_bit_count: int
    padding_bit_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "pixel_start": self.pixel_start,
            "pixel_end_exclusive": self.pixel_end_exclusive,
            "x_start": self.x_start,
            "x_end_exclusive": self.x_end_exclusive,
            "alpha_byte_start": self.alpha_byte_start,
            "alpha_byte_end_exclusive": self.alpha_byte_end_exclusive,
            "valid_bit_count": self.valid_bit_count,
            "padding_bit_count": self.padding_bit_count,
        }


@dataclass(frozen=True)
class WritableInterval:
    width: int
    height: int
    pixel_count: int
    color_byte_start: int
    color_byte_end_exclusive: int
    alpha_bit_start: int
    alpha_bit_end_exclusive: int
    alpha_byte_start: int
    alpha_byte_end_exclusive: int
    alpha_row_bytes: int
    alpha_padding_bits_per_row: int
    layout: str
    rows: tuple[WritableRowInterval, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "width": self.width,
            "height": self.height,
            "pixel_start": 0,
            "pixel_end_exclusive": self.pixel_count,
            "pixel_count": self.pixel_count,
            "color_byte_start": self.color_byte_start,
            "color_byte_end_exclusive": self.color_byte_end_exclusive,
            "color_byte_length": self.color_byte_end_exclusive - self.color_byte_start,
            "alpha_bit_start": self.alpha_bit_start,
            "alpha_bit_end_exclusive": self.alpha_bit_end_exclusive,
            "alpha_bit_count": self.alpha_bit_end_exclusive - self.alpha_bit_start,
            "alpha_byte_start": self.alpha_byte_start,
            "alpha_byte_end_exclusive": self.alpha_byte_end_exclusive,
            "alpha_byte_length": self.alpha_byte_end_exclusive - self.alpha_byte_start,
            "alpha_row_bytes": self.alpha_row_bytes,
            "alpha_padding_bits_per_row": self.alpha_padding_bits_per_row,
            "rows": [row.to_dict() for row in self.rows],
        }


@dataclass
class PackedFrame:
    frame_id: str
    frame_index: int
    width: int
    height: int
    color: bytes
    alpha: bytes
    alpha_layout: str = ALPHA_LAYOUT_ROW_MSB
    alpha_polarity: str = ALPHA_POLARITY_TRANSPARENT_ONE
    alpha_threshold: int = DEFAULT_ALPHA_THRESHOLD
    writable_interval: WritableInterval | None = None
    color_sha256: str | None = None
    alpha_sha256: str | None = None
    source_sha256: str | None = None
    backend: str = "python-reference"

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    def to_manifest_entry(self, color_file: str, alpha_file: str) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "frame_id": self.frame_id,
            "width": self.width,
            "height": self.height,
            "pixel_count": self.pixel_count,
            "color_file": color_file,
            "color_bytes": len(self.color),
            "color_sha256": self.color_sha256,
            "alpha_file": alpha_file,
            "alpha_bytes": len(self.alpha),
            "alpha_sha256": self.alpha_sha256,
            "alpha_layout": self.alpha_layout,
            "alpha_polarity": self.alpha_polarity,
            "alpha_threshold": self.alpha_threshold,
            "backend": self.backend,
            "source_sha256": self.source_sha256,
            "writable_interval": (
                self.writable_interval.to_dict() if self.writable_interval else None
            ),
        }


@dataclass
class RestoredFrame:
    frame_id: str
    frame_index: int
    width: int
    height: int
    rgba: bytes
    transparent_count: int
    opaque_count: int
    color_sha256: str | None = None
    alpha_sha256: str | None = None
    output_file: str | None = None

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    def summary(self) -> dict[str, Any]:
        return {
            "ok": True,
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "width": self.width,
            "height": self.height,
            "pixel_count": self.pixel_count,
            "rgba_bytes": len(self.rgba),
            "transparent_pixels": self.transparent_count,
            "opaque_pixels": self.opaque_count,
            "output_file": self.output_file,
            "color_sha256": self.color_sha256,
            "alpha_sha256": self.alpha_sha256,
        }


@dataclass
class FrameFailure:
    code: str
    reason: str
    frame_id: str | None = None
    frame_index: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "reason": self.reason,
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "details": self.details,
        }


@dataclass
class BatchRestoreResult:
    bundle_dir: str
    output_dir: str | None
    frames: list[RestoredFrame] = field(default_factory=list)
    failures: list[FrameFailure] = field(default_factory=list)
    pixel_records_path: str | None = None

    @property
    def ok(self) -> bool:
        return not self.failures

    def report(self) -> dict[str, Any]:
        return {
            "schema": "rgb565plane-restore-report/v1",
            "bundle_dir": self.bundle_dir,
            "output_dir": self.output_dir,
            "frame_count": len(self.frames) + len(self.failures),
            "restored_frame_count": len(self.frames),
            "failed_frame_count": len(self.failures),
            "ok": self.ok,
            "pixel_records_path": self.pixel_records_path,
            "frames": [frame.summary() for frame in self.frames],
            "failures": [failure.to_dict() for failure in self.failures],
        }
