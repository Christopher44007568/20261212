"""Public result types for the Gaussian-mixture responsibility kernel."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence


class ResponsibilityMatrix(Sequence[list[float]]):
    """Read-only row view over a compact flat responsibility buffer."""

    __slots__ = ("_flat", "rows", "cols")

    def __init__(self, values: Sequence[float], rows: int, cols: int) -> None:
        length = rows * cols
        if len(values) != length:
            raise ValueError(f"expected {length} responsibility cells, got {len(values)}")
        self._flat = array("d", values)
        self.rows = int(rows)
        self.cols = int(cols)

    @property
    def flat(self) -> array:
        return self._flat

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def __len__(self) -> int:
        return self.rows

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[row] for row in range(*index.indices(self.rows))]
        row = int(index)
        if row < 0:
            row += self.rows
        if row < 0 or row >= self.rows:
            raise IndexError("responsibility row out of range")
        start = row * self.cols
        return list(self._flat[start : start + self.cols])

    def __iter__(self) -> Iterator[list[float]]:
        for row in range(self.rows):
            yield self[row]

    def tolist(self) -> list[list[float]]:
        return [self[row] for row in range(self.rows)]

    def row_of(self, sample_id: str, sample_ids: Sequence[str]) -> list[float]:
        try:
            index = list(sample_ids).index(sample_id)
        except ValueError as exc:
            raise KeyError(f"unknown sample identity: {sample_id}") from exc
        return self[index]


@dataclass
class ComponentSpec:
    id: str
    weight: float
    mean: list[float]
    covariance: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "weight": self.weight,
            "mean": list(self.mean),
            "covariance": list(self.covariance),
        }


@dataclass
class ComponentStats:
    n: float
    sum_x: list[float]
    sum_xx: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "sum_x": list(self.sum_x),
            "sum_xx": list(self.sum_xx),
            "mean": (
                [value / self.n for value in self.sum_x] if self.n > 0.0 else None
            ),
        }


@dataclass
class ComponentState:
    id: str
    weight: float
    mean: list[float]
    covariance: list[float]
    stats: ComponentStats
    empty: bool
    recovered: bool = False
    nonempty_updates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "identity": self.id,
            "weight": self.weight,
            "mean": list(self.mean),
            "covariance": list(self.covariance),
            "stats": self.stats.to_dict(),
            "empty": self.empty,
            "recovered": self.recovered,
            "nonempty_updates": self.nonempty_updates,
        }


@dataclass
class Metrics:
    sample_count: int
    component_count: int
    pair_count: int
    responsibility_bytes: int
    scratch_bytes: int
    scratch_ratio: float
    elapsed_seconds: float
    pairs_per_second: float
    responsibility_mass: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "component_count": self.component_count,
            "pair_count": self.pair_count,
            "responsibility_bytes": self.responsibility_bytes,
            "scratch_bytes": self.scratch_bytes,
            "scratch_ratio": self.scratch_ratio,
            "elapsed_seconds": self.elapsed_seconds,
            "pairs_per_second": self.pairs_per_second,
            "responsibility_mass": self.responsibility_mass,
            "responsibility_entries": self.pair_count,
        }


@dataclass
class EStepResult:
    sample_ids: list[str]
    component_ids: list[str]
    responsibilities: ResponsibilityMatrix
    assignments: list[int]
    components: list[ComponentState]
    log_likelihood: float
    metrics: Metrics
    dim: int
    backend: str = "native"

    @property
    def sample_count(self) -> int:
        return self.metrics.sample_count

    @property
    def component_count(self) -> int:
        return self.metrics.component_count

    @property
    def pair_count(self) -> int:
        return self.metrics.pair_count

    @property
    def assignment_ids(self) -> list[str]:
        return [self.component_ids[index] for index in self.assignments]

    def responsibility_for(self, sample_id: str) -> dict[str, float]:
        row = self.responsibilities.row_of(sample_id, self.sample_ids)
        return dict(zip(self.component_ids, row))

    def records(self) -> list[dict[str, Any]]:
        """Return one row per sample-component pair with stable identities."""
        records: list[dict[str, Any]] = []
        for sample_index, sample_id in enumerate(self.sample_ids):
            assignment = self.component_ids[self.assignments[sample_index]]
            for component_index, component_id in enumerate(self.component_ids):
                records.append(
                    {
                        "sample_id": sample_id,
                        "component_id": component_id,
                        "sample_index": sample_index,
                        "component_index": component_index,
                        "responsibility": self.responsibilities[sample_index][component_index],
                        "assigned": component_id == assignment,
                    }
                )
        return records

    def to_dict(
        self,
        *,
        include_responsibilities: bool = True,
        include_flat_responsibilities: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema": "gmm-responsibility-result-v1",
            "backend": self.backend,
            "dim": self.dim,
            "sample_ids": list(self.sample_ids),
            "component_ids": list(self.component_ids),
            "assignments": list(self.assignments),
            "assignment_ids": self.assignment_ids,
            "components": [component.to_dict() for component in self.components],
            "log_likelihood": self.log_likelihood,
            "metrics": self.metrics.to_dict(),
            "responsibility_shape": list(self.responsibilities.shape),
        }
        if include_responsibilities:
            result["responsibilities"] = self.responsibilities.tolist()
        if include_flat_responsibilities:
            result["responsibilities_flat"] = list(self.responsibilities.flat)
        return result


@dataclass
class UpdateStep:
    iteration: int
    estep: EStepResult
    model_after: list[ComponentSpec]
    component_ids: list[str]
    weights_after: list[float]
    log_likelihood: float

    def to_dict(
        self,
        *,
        include_responsibilities: bool = False,
        include_flat_responsibilities: bool = False,
    ) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "log_likelihood": self.log_likelihood,
            "component_ids": list(self.component_ids),
            "weights_after": list(self.weights_after),
            "components": [
                {
                    "id": component.id,
                    "weight": component.weight,
                    "mean": list(component.mean),
                    "covariance": list(component.covariance),
                }
                for component in self.model_after
            ],
            "estep": self.estep.to_dict(
                include_responsibilities=include_responsibilities,
                include_flat_responsibilities=include_flat_responsibilities,
            ),
        }


@dataclass
class Trajectory:
    initial_model: list[ComponentSpec]
    steps: list[UpdateStep] = field(default_factory=list)
    final_estep: EStepResult | None = None
    final_model: list[ComponentSpec] = field(default_factory=list)

    def to_dict(
        self,
        *,
        include_responsibilities: bool = True,
        include_step_responsibilities: bool = False,
        include_flat_responsibilities: bool = False,
    ) -> dict[str, Any]:
        final = (
            self.final_estep.to_dict(
                include_responsibilities=include_responsibilities,
                include_flat_responsibilities=include_flat_responsibilities,
            )
            if self.final_estep is not None
            else None
        )
        return {
            "schema": "gmm-trajectory-v1",
            "initial_model": [component.to_dict() for component in self.initial_model],
            "steps": [
                step.to_dict(
                    include_responsibilities=include_step_responsibilities,
                    include_flat_responsibilities=include_flat_responsibilities,
                )
                for step in self.steps
            ],
            "final_model": [component.to_dict() for component in self.final_model],
            "final_estep": final,
        }
