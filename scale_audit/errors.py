"""Typed errors for scale audit inputs and recovery state."""

from __future__ import annotations


class ScaleAuditError(ValueError):
    """Base class for all scale audit validation failures."""


class ItemDefinitionError(ScaleAuditError):
    """An item catalog is incomplete or internally inconsistent."""


class ItemVersionConflictError(ScaleAuditError):
    """The same item identity was recovered with a different version or meaning."""


class InvalidScoreError(ScaleAuditError):
    """A rating is missing in a context where a numeric score was required or out of range."""


class DuplicateQuestionnaireError(ScaleAuditError):
    """The same questionnaire identity appeared with conflicting contents."""


class AuditStateError(ScaleAuditError):
    """An auditor lifecycle or snapshot state is invalid."""
