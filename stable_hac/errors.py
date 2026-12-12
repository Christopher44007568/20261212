"""Typed failures for stable hierarchical clustering."""


class HacError(ValueError):
    """Base class for input and contract violations."""


class InvalidLeafError(HacError):
    """A leaf identity is missing, duplicated, or not canonically encodable."""


class InvalidDistanceError(HacError):
    """A distance is non-finite or its endpoints are invalid."""


class ConflictingDistanceError(HacError):
    """The same undirected pair was reported with two different distances."""


class SnapshotError(HacError):
    """A recovery snapshot is malformed, tampered with, or incompatible."""


class EmptyInputError(HacError):
    """No active leaf can enter a hierarchy."""

