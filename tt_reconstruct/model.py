"""Public result and identity models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .tensor import Tensor


@dataclass(frozen=True)
class CoreIdentity:
    """Stable identity and global coordinate mapping for one TT core."""

    core_id: str
    canonical_id: str
    dimension_index: int
    dimension_name: str | None
    dimension_range: tuple[int, int]
    shape: tuple[int, int, int]
    rank_left: int
    rank_right: int
    ordered_fragment_ids: tuple[str, ...]
    ordered_node_ids: tuple[str | None, ...]
    shard_ranges: tuple[tuple[int, int], ...]
    declared_dimension_index: int | None = None
    identity_remapped: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_id": self.core_id,
            "canonical_id": self.canonical_id,
            "dimension_index": self.dimension_index,
            "dimension_name": self.dimension_name,
            "dimension_range": list(self.dimension_range),
            "shape": list(self.shape),
            "rank_left": self.rank_left,
            "rank_right": self.rank_right,
            "ordered_fragment_ids": list(self.ordered_fragment_ids),
            "ordered_node_ids": list(self.ordered_node_ids),
            "shard_ranges": [list(item) for item in self.shard_ranges],
            "declared_dimension_index": self.declared_dimension_index,
            "identity_remapped": self.identity_remapped,
            "notes": list(self.notes),
        }


@dataclass
class CoreReport:
    identity: CoreIdentity
    tensor: Tensor
    finite_report: dict[str, Any] = field(default_factory=dict)

    @property
    def core_id(self) -> str:
        return self.identity.core_id

    @property
    def gradient_shape(self) -> tuple[int, int, int]:
        return self.identity.shape


@dataclass
class GradientReport:
    identity: CoreIdentity
    tensor: Tensor
    finite_report: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderReport:
    ok: bool
    canonical_dimension_order: list[int]
    fragment_order: list[str]
    coverage: list[dict[str, Any]]
    empty_fragments_retained: int
    singleton_dimensions: list[int]
    reordered_groups: list[str]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "canonical_dimension_order": self.canonical_dimension_order,
            "fragment_order": self.fragment_order,
            "coverage": self.coverage,
            "empty_fragments_retained": self.empty_fragments_retained,
            "singleton_dimensions": self.singleton_dimensions,
            "reordered_groups": self.reordered_groups,
            "errors": self.errors,
            "warnings": self.warnings,
        }


@dataclass
class ReconstructionResult:
    tensor: Tensor
    cores: list[CoreReport]
    gradients: list[GradientReport]
    order: OrderReport
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    nan_policy: str = "isolate"

    @property
    def identities(self) -> list[CoreIdentity]:
        return [core.identity for core in self.cores]

    @property
    def dimension_gradients(self) -> dict[int, Tensor]:
        return {
            gradient.identity.dimension_index: gradient.tensor
            for gradient in self.gradients
        }

    def gradient_for_core(self, core_id: str) -> GradientReport:
        for gradient in self.gradients:
            if gradient.identity.core_id == core_id or (
                gradient.identity.canonical_id == core_id
            ):
                return gradient
        raise KeyError(f"unknown core identity: {core_id}")

    def summary(self) -> dict[str, Any]:
        return {
            "tensor_shape": list(self.tensor.shape),
            "tensor_elements": self.tensor.size,
            "tensor_bytes": self.tensor.nbytes,
            "core_count": len(self.cores),
            "order_ok": self.order.ok,
            "nan_policy": self.nan_policy,
            "warnings": self.warnings + self.order.warnings,
            "stats": self.stats,
            "cores": [core.identity.to_dict() for core in self.cores],
            "gradients": [
                {
                    "core_id": gradient.identity.core_id,
                    "dimension_index": gradient.identity.dimension_index,
                    "shape": list(gradient.tensor.shape),
                    "finite": gradient.finite_report.get("finite", True),
                    "nan_count": gradient.finite_report.get("nan_count", 0),
                    "inf_count": gradient.finite_report.get("inf_count", 0),
                    "max_abs": gradient.finite_report.get("max_abs", 0.0),
                }
                for gradient in self.gradients
            ],
        }

    def to_jsonable(self, include_data: bool = False) -> dict[str, Any]:
        payload = self.summary()
        if include_data:
            payload["tensor_data"] = self.tensor.to_list()
            payload["core_data"] = [core.tensor.to_list() for core in self.cores]
            payload["gradient_data"] = [
                gradient.tensor.to_list() for gradient in self.gradients
            ]
        return payload
