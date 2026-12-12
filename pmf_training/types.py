"""Public configuration and immutable output types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


CheckpointFormat = Literal["pmf-checkpoint/1"]
ConflictPolicy = Literal["keep_first", "error"]


@dataclass(frozen=True, slots=True)
class PMFConfig:
    """Numerical and persistence configuration for a PMF trainer."""

    rank: int = 4
    learning_rate: float = 0.02
    factor_regularization: float = 0.02
    bias_regularization: float = 0.02
    init_scale: float = 0.12
    seed: int = 20261212
    global_mean: float | None = None
    deduplicate: bool = True
    conflict_policy: ConflictPolicy = "keep_first"
    use_native: bool = True
    emit_regularization: bool = True
    rating_min: float | None = None
    rating_max: float | None = None
    checkpoint_format: CheckpointFormat = "pmf-checkpoint/1"

    def validate(self) -> None:
        if self.rank <= 0 or self.rank > 256:
            raise ValueError("rank must be between 1 and 256")
        if not (self.learning_rate > 0.0 and self.learning_rate < 10.0):
            raise ValueError("learning_rate must be positive and below 10")
        if self.factor_regularization < 0.0 or self.bias_regularization < 0.0:
            raise ValueError("regularization strengths must be non-negative")
        if self.init_scale <= 0.0 or not (self.init_scale < 100.0):
            raise ValueError("init_scale must be positive and below 100")
        if self.conflict_policy not in {"keep_first", "error"}:
            raise ValueError("unsupported conflict policy")
        if self.rating_min is not None and self.rating_max is not None:
            if self.rating_min > self.rating_max:
                raise ValueError("rating_min must not exceed rating_max")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.checkpoint_format,
            "rank": self.rank,
            "learning_rate": self.learning_rate,
            "factor_regularization": self.factor_regularization,
            "bias_regularization": self.bias_regularization,
            "init_scale": self.init_scale,
            "seed": self.seed,
            "global_mean": self.global_mean,
            "deduplicate": self.deduplicate,
            "conflict_policy": self.conflict_policy,
            "emit_regularization": self.emit_regularization,
            "rating_min": self.rating_min,
            "rating_max": self.rating_max,
            "update_rule": "bias-aware-pmf-sgd-v1",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PMFConfig":
        allowed = {
            "rank",
            "learning_rate",
            "factor_regularization",
            "bias_regularization",
            "init_scale",
            "seed",
            "global_mean",
            "deduplicate",
            "conflict_policy",
            "emit_regularization",
            "rating_min",
            "rating_max",
        }
        kwargs = {key: value for key, value in data.items() if key in allowed}
        config = cls(**kwargs)
        config.validate()
        return config


@dataclass(frozen=True, slots=True)
class RatingRecord:
    """One normalized rating event."""

    user_id: str
    item_id: str
    rating: float
    record_id: str | None = None
    version: int | None = None
    timestamp: float | int | None = None
    shard_id: str | None = None
    source_order: int | None = None

    @property
    def pair_key(self) -> tuple[str, str]:
        return self.user_id, self.item_id

    def canonical_payload(self) -> tuple[str, str, float, str | None, int | None, float | int | None]:
        return (
            self.user_id,
            self.item_id,
            float(self.rating),
            self.record_id,
            self.version,
            self.timestamp,
        )


@dataclass(slots=True)
class ObjectiveReport:
    """Current PMF objective and its components."""

    rating_count: int
    unique_pair_count: int
    data_loss: float
    factor_regularization: float
    bias_regularization: float
    regularization: float
    total_objective: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "rating_count": self.rating_count,
            "unique_pair_count": self.unique_pair_count,
            "data_loss": self.data_loss,
            "factor_regularization": self.factor_regularization,
            "bias_regularization": self.bias_regularization,
            "regularization": self.regularization,
            "total_objective": self.total_objective,
        }


@dataclass(slots=True)
class UpdateResult:
    """Result of applying one accepted or rejected rating."""

    accepted: bool
    sequence: int
    model_version: int
    user_id: str
    item_id: str
    rating: float
    score_before: float | None
    score_after: float | None
    residual: float | None
    user_version: int
    item_version: int
    user_created: bool
    item_created: bool
    duplicate: bool = False
    invalid: bool = False
    reason: str | None = None
    user_factor: list[float] = field(default_factory=list)
    item_factor: list[float] = field(default_factory=list)
    objective: ObjectiveReport | None = None
    regularization: float | None = None

    def to_event(self, *, include_factors: bool = True) -> dict[str, Any]:
        event: dict[str, Any] = {
            "type": "rating_update" if self.accepted else "rating_skipped",
            "sequence": self.sequence,
            "model_version": self.model_version,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "rating": self.rating,
            "score_before": self.score_before,
            "score_after": self.score_after,
            "residual": self.residual,
            "user_version": self.user_version,
            "item_version": self.item_version,
            "user_created": self.user_created,
            "item_created": self.item_created,
            "duplicate": self.duplicate,
            "invalid": self.invalid,
            "reason": self.reason,
        }
        if include_factors:
            event["user_factor"] = list(self.user_factor)
            event["item_factor"] = list(self.item_factor)
        if self.objective is not None:
            event["objective"] = self.objective.to_dict()
        if self.regularization is not None:
            event["regularization"] = self.regularization
        return event


@dataclass(slots=True)
class ShardRunReport:
    """Aggregate counters and timing for one shard replay."""

    shard_id: str
    path: str | None
    received: int
    accepted: int
    duplicates: int
    invalid: int
    conflicts: int
    empty: bool
    version_before: int
    version_after: int
    elapsed_seconds: float
    throughput_per_second: float
    objective: ObjectiveReport
    checkpoint_path: str | None = None
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EntitySnapshot:
    entity_id: str
    factor: tuple[float, ...]
    bias: float
    version: int
    update_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.entity_id,
            "factor": list(self.factor),
            "bias": self.bias,
            "version": self.version,
            "update_count": self.update_count,
        }


@dataclass(frozen=True, slots=True)
class PMFSnapshot:
    """Point-in-time trainer state suitable for publication."""

    model_version: int
    sequence: int
    global_mean: float
    config: PMFConfig
    users: tuple[EntitySnapshot, ...]
    items: tuple[EntitySnapshot, ...]
    objective: ObjectiveReport
    counts: dict[str, int]
    digest: str

    def to_dict(self, *, include_factors: bool = True) -> dict[str, Any]:
        return {
            "format": self.config.checkpoint_format,
            "model_version": self.model_version,
            "sequence": self.sequence,
            "global_mean": self.global_mean,
            "config": self.config.to_dict(),
            "users": [user.to_dict() for user in self.users if include_factors]
            if include_factors
            else [
                {"id": user.entity_id, "version": user.version, "update_count": user.update_count}
                for user in self.users
            ],
            "items": [item.to_dict() for item in self.items if include_factors]
            if include_factors
            else [
                {"id": item.entity_id, "version": item.version, "update_count": item.update_count}
                for item in self.items
            ],
            "objective": self.objective.to_dict(),
            "counts": dict(self.counts),
            "digest": self.digest,
        }
