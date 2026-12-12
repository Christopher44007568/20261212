"""Typed errors for Tensor Train shard reconstruction."""

from __future__ import annotations


class TTRecoverError(RuntimeError):
    """Base class for Tensor Train reconstruction errors."""


class ShardOrderError(TTRecoverError):
    """Raised when shard intervals are missing, overlapping, or reordered irreparably."""


class CoreIdentityError(TTRecoverError):
    """Raised when core identity, dimension index, and shape disagree."""


class GradientShapeError(TTRecoverError):
    """Raised when a gradient cannot be mapped to its canonical core."""


class NonFiniteCoreError(TTRecoverError):
    """Raised in strict policy when a core contains NaN or infinity."""
