"""Typed errors carrying the first inconsistent sample identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


class DcorAuditError(Exception):
    """Base class for the distance-correlation audit component."""


class DcorValidationError(DcorAuditError, ValueError):
    """Input shape, finite-value or pairing contract violation."""

    def __init__(
        self,
        message: str,
        first_inconsistent_sample: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.first_inconsistent_sample = first_inconsistent_sample or {
            "index": None,
            "sample_id": None,
            "reason": "validation_error",
        }


class DimensionMismatchError(DcorValidationError):
    """A shard or row uses a different dimension identity."""


class ShardConflictError(DcorAuditError):
    """Two shards with the same sample identity disagree."""

    def __init__(self, message: str, mismatch: dict[str, Any]) -> None:
        super().__init__(message)
        self.first_inconsistent_sample = mismatch
