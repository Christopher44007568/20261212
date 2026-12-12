"""Internal-consistency auditing for scales with versioned reverse items.

The public entry point is :func:`audit_scale`.  For streamed or sharded input,
use :class:`ScaleAuditor` and call :meth:`ScaleAuditor.feed_shard` repeatedly.
"""

from __future__ import annotations

from .catalog import ItemIdentity, normalize_item_specs, reverse_score
from .core import AuditReport, ScaleAuditor, audit_scale, audit_shards
from .errors import (
    AuditStateError,
    DuplicateQuestionnaireError,
    ItemDefinitionError,
    ItemVersionConflictError,
    InvalidScoreError,
    ScaleAuditError,
)
from .models import report_identity_signature
from .reference import reference_audit

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "AuditStateError",
    "DuplicateQuestionnaireError",
    "ItemDefinitionError",
    "ItemIdentity",
    "ItemVersionConflictError",
    "InvalidScoreError",
    "ScaleAuditError",
    "ScaleAuditor",
    "audit_scale",
    "audit_shards",
    "normalize_item_specs",
    "reference_audit",
    "report_identity_signature",
    "reverse_score",
]
