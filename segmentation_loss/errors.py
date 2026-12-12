"""Domain errors for segmentation loss."""


class SegmentationLossError(ValueError):
    """Base class for invalid segmentation inputs."""


class ShapeMismatchError(SegmentationLossError):
    """Prediction, target, validity, and identity metadata disagree."""


class ImageIdentityError(SegmentationLossError):
    """An image identity is missing, duplicated, or reused inconsistently."""


class DuplicatePixelError(SegmentationLossError):
    """One image coordinate carries conflicting duplicated payloads."""


class IncompleteImageError(SegmentationLossError):
    """A sharded image does not cover every spatial coordinate."""


class NonFiniteValueError(SegmentationLossError):
    """A numeric input contains NaN or infinity."""
