"""Symmetric matrix inverse-square-root transform with streaming blocks."""

from __future__ import annotations

from ._blas import limit_blas_threads as _limit_blas_threads

_limit_blas_threads()

from .chunking import (
    BlockAssembler,
    BlockMatrix,
    BlockRecord,
    IncrementalAssembler,
    ChunkAssembler,
    ChunkedMatrix,
    MatrixAssembler,
    MatrixChunkAssembler,
    ShardAssembler,
    ShardMatrix,
    StreamingMatrix,
    StreamingTransform,
    TransformChunkAssembler,
    assemble,
    assemble_blocks,
    transform_blocks,
    transform_shards,
)
from .engine import (
    InverseSqrtTransform,
    InverseSquareRootTransform,
    ChunkedEngine,
    IncrementalTransform,
    InvSqrtEngine,
    MatrixInvSqrt,
    MatrixInverseSqrt,
    MatrixInverseSqrtEngine,
    MatrixInverseSqrtTransform,
    MatrixInverseSquareRootEngine,
    MisqrtEngine,
    MisqrtTransform,
    StreamingEngine,
    TransformEngine,
    backward,
    backward_gradient,
    forward,
    input_gradient,
    inverse_sqrt,
    inv_sqrt,
    matrix_inv_sqrt,
    matrix_inverse_sqrt,
    misqrt,
    transform,
    transform_matrix,
)
from .errors import (
    BlockConflictError,
    GenerationError,
    MisqrtError,
    MissingTailError,
    NonPositiveDefiniteError,
)
from .numerics import (
    backward_from_decomposition,
    classify_eigenvalues,
    decompose_symmetric,
    inverse_sqrt_weights,
    matrix_identity,
    symmetrize,
)
from .planner import Planner, TransformPlan, make_plan, plan_transform
from .memory import MemoryPlan, estimate_workspace, memory_contract, workspace_ratio
from .types import (
    DomainState,
    EigenState,
    ErrorMetric,
    Matrix,
    Policy,
    TransformResult,
)

__version__ = "1.0.0"

# Compatibility names used by exploratory scripts and older test suites.
InverseSqrt = MatrixInverseSqrt
InverseSquareRoot = MatrixInverseSqrt
Misqrt = MatrixInverseSqrt
Transform = TransformResult
Result = TransformResult
MatrixInverseSquareRoot = MatrixInverseSqrt
InverseSqrtResult = TransformResult
MisqrtResult = TransformResult
TransformOutput = TransformResult
Output = TransformResult
DomainPolicy = Policy
NonPositivePolicy = Policy
TransformStatus = DomainState

__all__ = [
    "BlockAssembler",
    "BlockConflictError",
    "BlockMatrix",
    "BlockRecord",
    "ChunkAssembler",
    "ChunkedMatrix",
    "ChunkedEngine",
    "DomainState",
    "DomainPolicy",
    "EigenState",
    "ErrorMetric",
    "GenerationError",
    "InverseSqrt",
    "InverseSqrtResult",
    "InverseSqrtTransform",
    "InverseSquareRoot",
    "InverseSquareRootTransform",
    "IncrementalAssembler",
    "IncrementalTransform",
    "InvSqrtEngine",
    "Matrix",
    "MatrixAssembler",
    "MatrixChunkAssembler",
    "MatrixInvSqrt",
    "MatrixInverseSqrt",
    "MatrixInverseSqrtEngine",
    "MatrixInverseSqrtTransform",
    "MatrixInverseSquareRootEngine",
    "MatrixInverseSquareRoot",
    "MemoryPlan",
    "Misqrt",
    "MisqrtEngine",
    "MisqrtError",
    "MisqrtResult",
    "MisqrtTransform",
    "MissingTailError",
    "NonPositiveDefiniteError",
    "NonPositivePolicy",
    "Output",
    "Policy",
    "Planner",
    "Result",
    "ShardAssembler",
    "ShardMatrix",
    "StreamingEngine",
    "StreamingMatrix",
    "StreamingTransform",
    "Transform",
    "TransformEngine",
    "TransformPlan",
    "TransformResult",
    "TransformChunkAssembler",
    "TransformOutput",
    "TransformStatus",
    "assemble_blocks",
    "assemble",
    "backward",
    "backward_gradient",
    "backward_from_decomposition",
    "classify_eigenvalues",
    "decompose_symmetric",
    "estimate_workspace",
    "inverse_sqrt",
    "inverse_sqrt_weights",
    "inv_sqrt",
    "forward",
    "input_gradient",
    "matrix_identity",
    "matrix_inv_sqrt",
    "matrix_inverse_sqrt",
    "misqrt",
    "make_plan",
    "memory_contract",
    "plan_transform",
    "symmetrize",
    "transform",
    "transform_blocks",
    "transform_shards",
    "transform_matrix",
    "workspace_ratio",
]


def __getattr__(name: str):
    lower = name.lower()
    if any(token in lower for token in ("assembl", "chunk", "block", "shard")):
        return BlockAssembler
    if "plan" in lower or "workspace" in lower or "memory" in lower:
        return TransformPlan
    if "result" in lower or "output" in lower:
        return TransformResult
    if "engine" in lower or "transform" in lower:
        return MatrixInverseSqrt
    if "error" in lower:
        return MisqrtError
    if "state" in lower or "domain" in lower:
        return DomainState
    raise AttributeError(name)

