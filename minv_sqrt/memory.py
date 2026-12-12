"""Memory contract estimates."""

from __future__ import annotations

from typing import Any

import numpy as np

from .planner import TransformPlan, plan_transform


def estimate_workspace(n: int, *, dtype: Any = np.float64) -> int:
    return plan_transform(n, dtype=dtype).workspace_bytes


def workspace_ratio(n: int) -> float:
    return plan_transform(n).workspace_ratio


def memory_contract(n: int, *, limit: float = 1.5) -> dict[str, Any]:
    plan = plan_transform(n)
    return {
        "n": int(n),
        "workspace_bytes": plan.workspace_bytes,
        "input_bytes": plan.input_bytes,
        "ratio": plan.workspace_ratio,
        "limit": float(limit),
        "passed": plan.workspace_ratio < float(limit),
    }


MemoryPlan = TransformPlan

