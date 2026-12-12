"""Compatibility exports for loss-oriented imports."""

from .core import dice_loss, dice_loss_batch, dice_loss_per_image, soft_dice_loss
from .sharded import dice_loss_sharded

__all__ = [
    "dice_loss",
    "dice_loss_batch",
    "dice_loss_per_image",
    "dice_loss_sharded",
    "soft_dice_loss",
]
