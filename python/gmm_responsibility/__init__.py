"""Gaussian-mixture responsibility computation with stable component identity."""

from __future__ import annotations

from typing import Any, Sequence

from ._inputs import InputError
from ._types import (
    ComponentSpec,
    ComponentState,
    ComponentStats,
    EStepResult,
    Metrics,
    ResponsibilityMatrix,
    Trajectory,
    UpdateStep,
)
from .core import (
    DEFAULT_COVARIANCE_FLOOR,
    DEFAULT_EMPTY_WEIGHT_FLOOR,
    compute_responsibilities,
    compute_shards,
    gmm_responsibilities,
    gmm_responsibilities_sharded,
    native_available,
    responsibilities,
    run_em,
    run_em_shards,
    update_model,
)

__version__ = "1.0.0"
__all__ = [
    "ComponentSpec",
    "ComponentState",
    "ComponentStats",
    "DEFAULT_COVARIANCE_FLOOR",
    "DEFAULT_EMPTY_WEIGHT_FLOOR",
    "EStepResult",
    "GMMEngine",
    "InputError",
    "Metrics",
    "ResponsibilityMatrix",
    "Trajectory",
    "UpdateStep",
    "compute_responsibilities",
    "compute_shards",
    "gmm_responsibilities",
    "gmm_responsibilities_sharded",
    "native_available",
    "responsibilities",
    "run_em",
    "run_em_shards",
    "update_model",
]


class GMMEngine:
    """Small stateful facade; identities never depend on shard or row order."""

    def __init__(
        self,
        components: Sequence[Any],
        *,
        empty_policy: str = "freeze",
        empty_weight_floor: float = DEFAULT_EMPTY_WEIGHT_FLOOR,
        covariance_floor: float = DEFAULT_COVARIANCE_FLOOR,
        backend: str = "auto",
    ) -> None:
        self.components = list(components)
        self.empty_policy = empty_policy
        self.empty_weight_floor = empty_weight_floor
        self.covariance_floor = covariance_floor
        self.backend = backend
        self._was_empty = [False] * len(self.components)
        self._nonempty_updates = [0] * len(self.components)

    def _absorb_state(self, result: EStepResult) -> EStepResult:
        if len(result.components) != len(self._was_empty):
            self._was_empty = [False] * len(result.components)
            self._nonempty_updates = [0] * len(result.components)
        for index, component in enumerate(result.components):
            component.recovered = self._was_empty[index] and not component.empty
            if not component.empty:
                self._nonempty_updates[index] += 1
            component.nonempty_updates = self._nonempty_updates[index]
            self._was_empty[index] = component.empty
        return result

    def e_step(self, samples: Sequence[Any], *, sample_ids: Sequence[str] | None = None) -> EStepResult:
        return self._absorb_state(
            compute_responsibilities(
                samples,
                self.components,
                sample_ids=sample_ids,
                covariance_floor=self.covariance_floor,
                backend=self.backend,
            )
        )

    def e_step_shards(self, shards: Sequence[Any]) -> EStepResult:
        return self._absorb_state(
            compute_shards(
                shards,
                self.components,
                covariance_floor=self.covariance_floor,
                backend=self.backend,
            )
        )

    def fit(
        self,
        samples: Sequence[Any],
        *,
        iterations: int = 1,
        sample_ids: Sequence[str] | None = None,
    ) -> Trajectory:
        trajectory = run_em(
            samples,
            self.components,
            iterations=iterations,
            sample_ids=sample_ids,
            empty_policy=self.empty_policy,
            empty_weight_floor=self.empty_weight_floor,
            covariance_floor=self.covariance_floor,
            backend=self.backend,
            initial_empty=self._was_empty,
            initial_nonempty_updates=self._nonempty_updates,
        )
        self.components = list(trajectory.final_model)
        if trajectory.final_estep is not None:
            self._was_empty = [
                component.empty for component in trajectory.final_estep.components
            ]
            self._nonempty_updates = [
                component.nonempty_updates
                for component in trajectory.final_estep.components
            ]
        return trajectory


GMMResponsibilityEngine = GMMEngine
ResponsibilityEngine = GMMEngine
