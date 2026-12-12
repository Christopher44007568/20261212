"""Immutable public data model for sharded ArcFace."""

from __future__ import annotations

import array
from dataclasses import dataclass, field
from typing import Any, Mapping


DoubleArray = array.array


@dataclass(frozen=True, slots=True)
class ArcFaceConfig:
    """Numerical definition shared by the fast path and the reference.

    ``scale`` and ``margin`` follow the ordinary additive angular-margin
    ArcFace definition.  When ``normalize`` is true, both embedding and class
    weight rows are L2-normalized and gradients are returned with respect to
    the original (unnormalized) rows.
    """

    scale: float = 64.0
    margin: float = 0.5
    eps: float = 1e-15
    normalize: bool = True
    reduction: str = "mean"
    easy_margin: bool = False

    def __post_init__(self) -> None:
        if not self.scale > 0.0:
            raise ValueError("scale must be positive")
        if not 0.0 <= self.margin < 3.141592653589793:
            raise ValueError("margin must be in [0, pi)")
        if not 0.0 < self.eps < 1e-3:
            raise ValueError("eps must be in (0, 1e-3)")
        if self.reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'")


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Proof that the shards form one exact global class vocabulary."""

    expected_classes: int
    observed_classes: int
    complete: bool
    shard_count: int
    nonempty_shard_count: int
    shard_class_counts: tuple[int, ...]
    sample_counts: tuple[int, ...]
    missing_class_ids: tuple[int, ...]
    duplicate_class_ids: tuple[int, ...]
    checksum: str
    verification_items: int
    verification_bytes: int
    class_order: tuple[int, ...]

    @property
    def class_counts(self) -> tuple[int, ...]:
        """Per-shard number of physical class rows."""
        return self.shard_class_counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_classes": self.expected_classes,
            "observed_classes": self.observed_classes,
            "complete": self.complete,
            "shard_count": self.shard_count,
            "nonempty_shard_count": self.nonempty_shard_count,
            "shard_class_counts": list(self.shard_class_counts),
            "sample_counts": list(self.sample_counts),
            "missing_class_ids": list(self.missing_class_ids),
            "duplicate_class_ids": list(self.duplicate_class_ids),
            "checksum": self.checksum,
            "verification_items": self.verification_items,
            "verification_bytes": self.verification_bytes,
            "class_order": list(self.class_order),
        }


@dataclass(frozen=True, slots=True)
class RunStats:
    """Cost accounting for one forward/backward request."""

    native: bool
    threads: int
    tile_samples: int
    full_logits_bytes: int
    scratch_bytes: int
    verification_bytes: int
    extra_bytes: int
    extra_fraction: float
    verification_seconds: float
    compute_seconds: float
    total_seconds: float
    complete_coverage: bool
    samples: int = 0

    @property
    def speed_target_valid(self) -> bool:
        return self.complete_coverage

    @property
    def memory_target_valid(self) -> bool:
        return self.complete_coverage and self.extra_fraction < 0.25

    @property
    def samples_per_second(self) -> float:
        return self.samples / self.total_seconds if self.total_seconds > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "native": self.native,
            "threads": self.threads,
            "tile_samples": self.tile_samples,
            "full_logits_bytes": self.full_logits_bytes,
            "scratch_bytes": self.scratch_bytes,
            "verification_bytes": self.verification_bytes,
            "extra_bytes": self.extra_bytes,
            "extra_fraction": self.extra_fraction,
            "verification_seconds": self.verification_seconds,
            "compute_seconds": self.compute_seconds,
            "total_seconds": self.total_seconds,
            "complete_coverage": self.complete_coverage,
            "samples": self.samples,
            "samples_per_second": self.samples_per_second,
            "speed_target_valid": self.speed_target_valid,
            "memory_target_valid": self.memory_target_valid,
        }


@dataclass(frozen=True, slots=True)
class ArcFaceResult:
    """Forward values and reverse-mode gradients in global class order."""

    target_angles: DoubleArray
    target_cosines: DoubleArray
    target_margin_cosines: DoubleArray
    target_logits: DoubleArray
    sample_losses: DoubleArray
    loss: float
    loss_sum: float
    class_counts: tuple[int, ...]
    shard_class_counts: tuple[int, ...]
    coverage: CoverageReport
    grad_embeddings: DoubleArray
    grad_weights: DoubleArray
    grad_weights_by_shard: tuple[DoubleArray, ...]
    grad_target_cosines: DoubleArray
    stats: RunStats
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def target_angle(self) -> DoubleArray:
        return self.target_angles

    @property
    def cosine(self) -> DoubleArray:
        return self.target_cosines

    @property
    def target_cosine(self) -> DoubleArray:
        return self.target_cosines

    @property
    def gradients(self) -> dict[str, DoubleArray]:
        return {
            "embeddings": self.grad_embeddings,
            "weights": self.grad_weights,
        }

    @property
    def class_count(self) -> int:
        return self.coverage.expected_classes

    @property
    def grad_embedding(self) -> DoubleArray:
        return self.grad_embeddings

    @property
    def grad_weight(self) -> DoubleArray:
        return self.grad_weights

    @property
    def loss_mean(self) -> float:
        return self.loss

    @property
    def angles(self) -> DoubleArray:
        return self.target_angles

    @property
    def cosines(self) -> DoubleArray:
        return self.target_cosines

    @property
    def losses(self) -> DoubleArray:
        return self.sample_losses

    @property
    def target_logit_values(self) -> DoubleArray:
        return self.target_logits

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self, *, include_gradients: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "target_angle": list(self.target_angles),
            "target_cosine": list(self.target_cosines),
            "target_margin_cosine": list(self.target_margin_cosines),
            "target_logit": list(self.target_logits),
            "sample_losses": list(self.sample_losses),
            "loss": self.loss,
            "loss_sum": self.loss_sum,
            "class_counts": list(self.class_counts),
            "shard_class_counts": list(self.shard_class_counts),
            "coverage": self.coverage.to_dict(),
            "stats": self.stats.to_dict(),
            "metadata": dict(self.metadata),
        }
        if include_gradients:
            result["grad_embeddings"] = list(self.grad_embeddings)
            result["grad_weights"] = list(self.grad_weights)
            result["grad_target_cosines"] = list(self.grad_target_cosines)
            result["gradients"] = {
                "embeddings": list(self.grad_embeddings),
                "weights": list(self.grad_weights),
            }
        return result
