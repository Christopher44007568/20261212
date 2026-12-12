"""Versioned probabilistic matrix factorization training toolkit."""

from .engine import PMFTrainer, ShardRunReport, UpdateResult
from .errors import (
    CheckpointFormatError,
    DuplicateRatingError,
    InvalidRatingError,
    PMFError,
    VersionConflictError,
)
from .fast import FastPMFTrainer
from .reference import HighPrecisionPMFReference
from .types import PMFConfig, PMFSnapshot, RatingRecord

__version__ = "1.0.0"

__all__ = [
    "PMFTrainer",
    "ShardRunReport",
    "UpdateResult",
    "PMFConfig",
    "PMFSnapshot",
    "RatingRecord",
    "FastPMFTrainer",
    "HighPrecisionPMFReference",
    "PMFError",
    "CheckpointFormatError",
    "DuplicateRatingError",
    "InvalidRatingError",
    "VersionConflictError",
    "__version__",
]
