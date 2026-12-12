"""Isolated per-image soft Dice loss for segmentation batches."""

from .core import (
    DiceLoss,
    PerImageDiceLoss,
    dice_loss,
    dice_loss_batch,
    dice_loss_per_image,
    per_image_dice_loss,
    soft_dice_loss,
)
from .benchmark import run_benchmark
from .errors import (
    DuplicatePixelError,
    ImageIdentityError,
    IncompleteImageError,
    NonFiniteValueError,
    SegmentationLossError,
    ShapeMismatchError,
)
from .reference import high_precision_dice_reference
from .result import (
    DENOMINATOR_DEGENERATE,
    DENOMINATOR_EMPTY_SUPPORT,
    DENOMINATOR_EMPTY_TARGET,
    DENOMINATOR_NO_VALID,
    DENOMINATOR_NONEMPTY,
    DiceResult,
)
from .sharded import DiceShard, ImageFragment, dice_loss_sharded

__all__ = [
    "DENOMINATOR_DEGENERATE",
    "DENOMINATOR_EMPTY_SUPPORT",
    "DENOMINATOR_EMPTY_TARGET",
    "DENOMINATOR_NO_VALID",
    "DENOMINATOR_NONEMPTY",
    "DiceResult",
    "DiceLoss",
    "DiceShard",
    "DuplicatePixelError",
    "ImageFragment",
    "ImageIdentityError",
    "IncompleteImageError",
    "NonFiniteValueError",
    "PerImageDiceLoss",
    "SegmentationLossError",
    "ShapeMismatchError",
    "dice_loss",
    "dice_loss_batch",
    "dice_loss_per_image",
    "dice_loss_sharded",
    "high_precision_dice_reference",
    "per_image_dice_loss",
    "soft_dice_loss",
    "run_benchmark",
]

__version__ = "1.0.0"
