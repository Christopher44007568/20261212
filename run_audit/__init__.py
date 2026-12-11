"""Run-segment randomness audit for binary event sequences."""

from .core import (
    AnomalyPosition,
    AuditResult,
    ChunkStatus,
    InvalidBitError,
    RunAuditor,
    RunAuditError,
    RunIdentity,
    RunTestResult,
    audit,
    audit_chunked,
    audit_sequence,
    audit_split,
    coerce_event_bytes,
    long_run_threshold,
)
from .reference import reference_audit, reference_runs

__all__ = [
    "AnomalyPosition",
    "AuditResult",
    "ChunkStatus",
    "InvalidBitError",
    "RunAuditor",
    "RunAuditError",
    "RunIdentity",
    "RunTestResult",
    "audit",
    "audit_chunked",
    "audit_sequence",
    "audit_split",
    "coerce_event_bytes",
    "long_run_threshold",
    "reference_audit",
    "reference_runs",
]

__version__ = "0.1.0"
