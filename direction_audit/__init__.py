"""Circular direction audit for streamed angle observations.

The public entry point is :func:`audit_directions`.  The package keeps an
exact normalized-angle to count histogram, so its state grows with the number
of real direction buckets rather than with a fixed angular grid.
"""

from .core import (
    DirectionAuditor,
    DirectionAuditError,
    audit_buckets,
    audit_directions,
    merge_auditors,
    normalize_angle,
)

__all__ = [
    "DirectionAuditor",
    "DirectionAuditError",
    "audit_buckets",
    "audit_directions",
    "merge_auditors",
    "normalize_angle",
]

__version__ = "1.0.0"
