"""Domain and state errors for the inverse-square-root transform."""

from __future__ import annotations


class MisqrtError(ValueError):
    """Base class for deterministic input failures."""


class NonPositiveDefiniteError(MisqrtError):
    """Raised when a policy requires rejection of a non-positive matrix."""

    def __init__(self, message: str, *, eigenvalues=None, state: str = "non_positive_definite"):
        super().__init__(message)
        self.eigenvalues = eigenvalues
        self.state = state


class BlockConflictError(MisqrtError):
    """Raised when two deliveries disagree for the same canonical rows."""


class MissingTailError(MisqrtError):
    """Raised when finalization would omit canonical rows."""


class GenerationError(MisqrtError):
    """Raised when a block cannot be attributed to the active generation."""

