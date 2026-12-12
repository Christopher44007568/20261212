"""Cubic spline construction, evaluation, interval ownership, and restore."""

from ._native import version
from .spline import (
    BoundaryMode,
    IntervalInfo,
    IntervalState,
    QueryResult,
    QueryState,
    Spline,
    SplineError,
    build,
    evaluate,
    is_finite_query,
)

__all__ = [
    "BoundaryMode",
    "IntervalInfo",
    "IntervalState",
    "QueryResult",
    "QueryState",
    "Spline",
    "SplineError",
    "build",
    "evaluate",
    "is_finite_query",
    "version",
]

__version__ = "1.0.0"
