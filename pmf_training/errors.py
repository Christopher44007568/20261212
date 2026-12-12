"""Typed errors for PMF training and recovery."""

from __future__ import annotations


class PMFError(RuntimeError):
    """Base class for all PMF training failures."""


class InvalidRatingError(PMFError):
    """A rating or entity identifier is not acceptable."""


class DuplicateRatingError(PMFError):
    """A repeated user-item pair conflicts with the stored rating."""


class CheckpointFormatError(PMFError):
    """A checkpoint is incomplete, incompatible, or contains duplicated state."""


class VersionConflictError(PMFError):
    """A stale snapshot or checkpoint version was submitted."""


class NativeKernelError(PMFError):
    """The native kernel returned an invalid status."""
