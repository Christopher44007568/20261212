"""Domain errors for the class-sharded ArcFace item."""

from __future__ import annotations


class ArcFaceError(ValueError):
    """Base class for all validation failures."""


class ShapeError(ArcFaceError):
    """An input tensor or metadata shape is inconsistent."""


class IncompleteCoverageError(ArcFaceError):
    """The supplied shards do not cover the declared global vocabulary."""

    def __init__(self, missing: tuple[int, ...], message: str | None = None) -> None:
        self.missing = missing
        super().__init__(
            message
            or f"class shards miss {len(missing)} global class id(s): "
            f"{list(missing[:16])}{'...' if len(missing) > 16 else ''}"
        )


class DuplicateClassError(ArcFaceError):
    """A global class id occurs in more than one physical shard row."""


class LabelOutOfRangeError(ArcFaceError):
    """A batch label is not a declared global class id."""


class MissingTargetClassError(ArcFaceError):
    """A batch target label is absent from the supplied class shards."""


class NonFiniteInputError(ArcFaceError):
    """An input contains NaN or infinity."""


class ZeroNormError(ArcFaceError):
    """L2 normalization was requested for a zero or non-finite vector."""


class NativeKernelError(RuntimeError):
    """The optional compiled kernel rejected a request."""

