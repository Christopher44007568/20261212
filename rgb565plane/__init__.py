"""RGB565 A1 batch packing and restoration toolkit."""

from .bundle import load_packed_frame, read_manifest, restore_bundle, write_packed_bundle
from .codec import ensure_native_library, native_available, pack_batch, pack_frame, restore_packed
from .errors import (
    BundleFormatError,
    FrameDecodeError,
    FrameValidationError,
    NativeBackendError,
    RGB565PlaneError,
)
from .model import (
    DEFAULT_ALPHA_THRESHOLD,
    FORMAT_NAME,
    FORMAT_VERSION,
    BatchRestoreResult,
    Frame,
    FrameFailure,
    PackedFrame,
    RestoredFrame,
    WritableInterval,
)
from .pipeline import pack_directory, restore_directory
from .reference import (
    build_writable_interval,
    expand_rgb565,
    iter_pixel_records,
    pack_frame_naive,
    restore_frame_naive,
    rgb565_word,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_ALPHA_THRESHOLD",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "BatchRestoreResult",
    "BundleFormatError",
    "Frame",
    "FrameDecodeError",
    "FrameFailure",
    "FrameValidationError",
    "NativeBackendError",
    "PackedFrame",
    "RestoredFrame",
    "RGB565PlaneError",
    "WritableInterval",
    "build_writable_interval",
    "ensure_native_library",
    "expand_rgb565",
    "iter_pixel_records",
    "load_packed_frame",
    "native_available",
    "pack_batch",
    "pack_directory",
    "pack_frame",
    "pack_frame_naive",
    "read_manifest",
    "restore_bundle",
    "restore_directory",
    "restore_frame_naive",
    "restore_packed",
    "rgb565_word",
    "write_packed_bundle",
]
