#!/usr/bin/env python3
"""Root-level convenience module for the distance-correlation component."""

from __future__ import annotations

from dcor_audit import (
    DistanceCorrelationAuditor,
    DistanceCorrelationResult,
    compute_distance_correlation,
    distance_correlation,
    reference_distance_correlation,
)
from dcor_audit.cli import main

__all__ = [
    "DistanceCorrelationAuditor",
    "DistanceCorrelationResult",
    "compute_distance_correlation",
    "distance_correlation",
    "reference_distance_correlation",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
