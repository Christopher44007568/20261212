"""Leading-digit compliance audit with a high-precision reference."""

from .reference import (
    DEFAULT_POLICY,
    AuditReferenceAccumulator,
    audit_records,
    leading_digit_text,
)

__all__ = [
    "DEFAULT_POLICY",
    "AuditReferenceAccumulator",
    "audit_records",
    "leading_digit_text",
]

__version__ = "1.0.0"
