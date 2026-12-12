"""Workspace planning helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TransformPlan:
    n: int
    input_bytes: int
    workspace_bytes: int
    output_bytes: int
    gradient_bytes: int
    workspace_ratio: float
    native: bool = True

    @property
    def scratch_bytes(self) -> int:
        return self.workspace_bytes

    @property
    def ratio(self) -> float:
        return self.workspace_ratio

    @property
    def within_budget(self) -> bool:
        return self.workspace_ratio < 1.5

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "input_bytes": self.input_bytes,
            "workspace_bytes": self.workspace_bytes,
            "output_bytes": self.output_bytes,
            "gradient_bytes": self.gradient_bytes,
            "workspace_ratio": self.workspace_ratio,
            "native": self.native,
        }


def plan_transform(n: int, *, native: bool = True, dtype: Any = np.float64) -> TransformPlan:
    itemsize = np.dtype(dtype).itemsize
    matrix_bytes = int(n) * int(n) * itemsize
    return TransformPlan(
        n=int(n),
        input_bytes=matrix_bytes,
        workspace_bytes=matrix_bytes + int(n) * itemsize,
        output_bytes=matrix_bytes,
        gradient_bytes=matrix_bytes,
        workspace_ratio=(matrix_bytes + int(n) * itemsize) / matrix_bytes if matrix_bytes else 1.0,
        native=bool(native),
    )


make_plan = plan_transform


class Planner:
    def plan(self, n: int, **kwargs: Any) -> TransformPlan:
        return plan_transform(n, **kwargs)

    __call__ = plan

