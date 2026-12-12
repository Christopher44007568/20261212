"""Spatial autocorrelation audit for sharded grid adjacency."""

from __future__ import annotations

from .audit import SpatialAuditor, audit_payload, audit_shards, build_report
from .boundary import audit_boundaries
from .errors import BoundaryVerificationError, ContractError, SpatialAuditError
from .ledger import Ledger
from .moran import compute_moran
from .options import AuditOptions
from .significance import significance_report

__version__ = "1.0.0"
__all__ = [
    "AuditOptions",
    "BoundaryVerificationError",
    "ContractError",
    "Ledger",
    "SpatialAuditor",
    "SpatialAuditError",
    "audit_boundaries",
    "audit_payload",
    "audit_shards",
    "build_report",
    "compute_moran",
    "significance_report",
]
