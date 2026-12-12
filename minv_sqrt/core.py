"""Compatibility surface for the transform core."""

from __future__ import annotations

from .engine import (
    InverseSqrtTransform,
    InverseSquareRootTransform,
    MatrixInverseSqrt,
    MatrixInverseSqrtEngine,
    MatrixInverseSqrtTransform,
    MisqrtEngine,
    TransformEngine,
    inverse_sqrt,
    inv_sqrt,
    matrix_inv_sqrt,
    matrix_inverse_sqrt,
    misqrt,
    transform,
    transform_matrix,
)
from .numerics import (
    backward_from_decomposition,
    build_transform,
    classify_eigenvalues,
    decompose_symmetric,
    inverse_sqrt_weights,
    matrix_identity,
    symmetrize,
)
from .types import DomainState, EigenState, ErrorMetric, Matrix, Policy, TransformResult
from .planner import Planner, TransformPlan, make_plan, plan_transform
from .memory import MemoryPlan, estimate_workspace, memory_contract, workspace_ratio

__all__ = [name for name in globals() if not name.startswith("_")]

