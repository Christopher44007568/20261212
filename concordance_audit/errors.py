"""Typed errors for concordance audit inputs and identity resolution."""

from __future__ import annotations


class ConcordanceAuditError(Exception):
    """Base class for expected audit failures."""


class InputFormatError(ConcordanceAuditError):
    """Raised when an input file or record cannot be interpreted."""


class IdentityConflictError(ConcordanceAuditError):
    """Raised when one identity has incompatible outcome records."""


class IntervalError(ConcordanceAuditError):
    """Raised when an interval request has invalid parameters."""
