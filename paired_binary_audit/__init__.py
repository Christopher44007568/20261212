"""Paired binary reconciliation and Tango score interval audit."""

from .core import (
    SCHEMA_VERSION,
    PairBinaryAuditor,
    analyze_pairs,
    analyze_records,
    analyze_shards,
    analyze_long_events,
    normalize_binary_value,
    normalize_side,
)
from .interval import tango_score_interval

__all__ = [
    "SCHEMA_VERSION",
    "PairBinaryAuditor",
    "analyze_long_events",
    "analyze_pairs",
    "analyze_records",
    "analyze_shards",
    "normalize_binary_value",
    "normalize_side",
    "tango_score_interval",
]

__version__ = "1.0.0"
