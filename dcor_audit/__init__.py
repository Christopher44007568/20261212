"""Rotation-invariant distance correlation audit component.

Public entry points are intentionally small and JSON-friendly.
"""

from .core import (
    DistanceCorrelationResult,
    DimensionIdentity,
    compute_distance_correlation,
    distance_correlation,
    normalize_pair,
)
from .reference import reference_distance_correlation
from .sharding import DistanceCorrelationAuditor, ShardError
from .invariants import Check, first_row_mismatch, run_invariant_suite

__version__ = "1.0.0"

__all__ = [
    "DistanceCorrelationResult",
    "DimensionIdentity",
    "compute_distance_correlation",
    "distance_correlation",
    "normalize_pair",
    "reference_distance_correlation",
    "DistanceCorrelationAuditor",
    "ShardError",
    "run_invariant_suite",
    "first_row_mismatch",
    "Check",
    "__version__",
]
