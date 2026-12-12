"""Exact class-sharded ArcFace for large vocabularies."""

from .engine import (
    ArcFaceSharded,
    ArcFaceTrainer,
    ShardedArcFace,
    ShardedArcFaceTrainer,
    arcface_forward_backward,
    arcface_loss,
    arcface_sharded_loss,
    sharded_arcface,
    sharded_arcface_forward_backward,
    sharded_loss,
)
from .errors import (
    ArcFaceError,
    DuplicateClassError,
    IncompleteCoverageError,
    LabelOutOfRangeError,
    MissingTargetClassError,
    NativeKernelError,
    NonFiniteInputError,
    ShapeError,
    ZeroNormError,
)
from .model import ArcFaceConfig, ArcFaceResult, CoverageReport, RunStats
from .native import NATIVE_AVAILABLE
from .reference import ReferenceOutput, full_vocab_reference, reference_arcface
from .sharding import (
    ClassBank,
    ClassShard,
    ClassWeightShard,
    build_bank,
    coerce_shard,
    restore_shards,
    restore_class_shards,
    verify_coverage,
)

__all__ = [
    "ArcFaceConfig",
    "ArcFaceError",
    "ArcFaceResult",
    "ArcFaceTrainer",
    "ArcFaceSharded",
    "ClassBank",
    "ClassShard",
    "ClassWeightShard",
    "CoverageReport",
    "DuplicateClassError",
    "IncompleteCoverageError",
    "LabelOutOfRangeError",
    "MissingTargetClassError",
    "NATIVE_AVAILABLE",
    "NativeKernelError",
    "NonFiniteInputError",
    "ReferenceOutput",
    "RunStats",
    "ShardedArcFace",
    "ShardedArcFaceTrainer",
    "ShapeError",
    "ZeroNormError",
    "arcface_forward_backward",
    "arcface_loss",
    "arcface_sharded_loss",
    "build_bank",
    "coerce_shard",
    "full_vocab_reference",
    "reference_arcface",
    "restore_shards",
    "restore_class_shards",
    "sharded_arcface",
    "sharded_arcface_forward_backward",
    "sharded_loss",
    "verify_coverage",
]

__version__ = "0.1.0"
