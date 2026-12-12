"""Exception types for the cross-correlation lag audit package."""

from __future__ import annotations


class CrossLagAuditError(Exception):
    """Base class for all predictable audit failures."""


class InputValidationError(CrossLagAuditError):
    """Raised when an input stream does not match the supported contract."""


class TimeGridError(CrossLagAuditError):
    """Raised when timestamp identities cannot be placed on one common grid."""


class NativeKernelError(CrossLagAuditError):
    """Raised when the optional C++ kernel cannot be loaded or executed."""
