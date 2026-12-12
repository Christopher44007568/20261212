"""Deterministic single-linkage hierarchical clustering.

The public surface is intentionally small: :func:`cluster` accepts a complete
pair stream, :class:`HierarchyBuilder` adds shard recovery, and
:func:`reference_hierarchy` is the independent whole-input oracle.
"""

from .core import (
    HierarchyBuilder,
    build_hierarchy,
    cluster,
    cluster_dense,
    cluster_points,
    reference_hierarchy,
)
from .errors import (
    ConflictingDistanceError,
    EmptyInputError,
    HacError,
    InvalidDistanceError,
    InvalidLeafError,
    SnapshotError,
)
from .model import (
    SCHEMA_VERSION,
    Hierarchy,
    Merge,
    TieGroup,
)
from .native import (
    NativeUnavailableError,
    cluster_dense_native,
    native_binary,
    native_dense_merges,
)

__all__ = [
    "SCHEMA_VERSION",
    "ConflictingDistanceError",
    "EmptyInputError",
    "HacError",
    "Hierarchy",
    "HierarchyBuilder",
    "InvalidDistanceError",
    "InvalidLeafError",
    "Merge",
    "NativeUnavailableError",
    "SnapshotError",
    "TieGroup",
    "build_hierarchy",
    "cluster",
    "cluster_dense",
    "cluster_dense_native",
    "cluster_points",
    "native_binary",
    "native_dense_merges",
    "reference_hierarchy",
]

