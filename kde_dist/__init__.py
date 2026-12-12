"""Distributed kernel density aggregation.

Public API:
    DistributionState -- canonical, mergeable KDE shard state.
    merge             -- commutative/associative shard merge.
    aggregate         -- log density / mass / bandwidth gradient / active kernels.
    snapshot, restore, recover -- versioned persistence and stale-safe recovery.
"""

from .core import (
    AggregateResult,
    DistributionState,
    StaleVersionError,
    aggregate,
    merge,
    recover,
    restore,
    snapshot,
)

__all__ = [
    "AggregateResult",
    "DistributionState",
    "StaleVersionError",
    "aggregate",
    "merge",
    "recover",
    "restore",
    "snapshot",
]

__version__ = "0.1.0"
