"""Auditable survival concordance audit toolkit."""

from .audit import audit_records
from .engine import (
    count_pair_tally,
    iter_comparable_pairs,
    tally_pairs,
)
from .errors import ConcordanceAuditError, IdentityConflictError, InputFormatError
from .identity import normalize_identities, pair_identity_checksum
from .model import (
    SCHEMA_VERSION,
    ComparablePair,
    Interval,
    PairRelation,
    PairTally,
    Record,
    ScoreDirection,
    TimeRelation,
)

__all__ = [
    "SCHEMA_VERSION",
    "ComparablePair",
    "ConcordanceAuditError",
    "IdentityConflictError",
    "InputFormatError",
    "Interval",
    "PairRelation",
    "PairTally",
    "Record",
    "ScoreDirection",
    "TimeRelation",
    "audit_records",
    "count_pair_tally",
    "iter_comparable_pairs",
    "normalize_identities",
    "pair_identity_checksum",
    "tally_pairs",
]

__version__ = "1.0.0"
