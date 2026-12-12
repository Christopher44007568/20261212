"""Typed errors for the spatial autocorrelation audit."""

from __future__ import annotations


class SpatialAuditError(Exception):
    """Base class for audit input and verification failures."""


class ContractError(SpatialAuditError):
    """The supplied batch violates the audit data contract."""


class BoundaryVerificationError(SpatialAuditError):
    """Boundary or direction evidence contradicts the grid coordinates."""
