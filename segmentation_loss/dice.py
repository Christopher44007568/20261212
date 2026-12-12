"""Dice-specific compatibility exports."""

from .core import DiceLoss, PerImageDiceLoss, dice_loss, dice_loss_batch
from .result import DiceResult

__all__ = [
    "DiceLoss",
    "DiceResult",
    "PerImageDiceLoss",
    "dice_loss",
    "dice_loss_batch",
]
