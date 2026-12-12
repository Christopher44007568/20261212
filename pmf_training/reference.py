"""Independent high-precision reference trajectory for differential tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from typing import Any

from .identity import (
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    ITEM_SALT,
    USER_SALT,
    canonical_entity_id,
    stable_hash64,
)
from .types import PMFConfig, RatingRecord


def decimal_value(value: float | int | str | None) -> Decimal:
    if value is None:
        return Decimal(0)
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


@dataclass(slots=True)
class ReferenceEntity:
    entity_id: str
    factors: list[Decimal] = field(default_factory=list)
    bias: Decimal = Decimal(0)
    version: int = 0
    update_count: int = 0


class HighPrecisionPMFReference:
    """Decimal replay of the same bias-aware PMF SGD rule.

    This implementation is intentionally separate from the float64/C engine.
    It is used by ``acceptance.py`` to measure trajectory differences far below
    the requested ``1e-6`` gate.
    """

    def __init__(self, config: PMFConfig, precision: int = 60) -> None:
        if precision < 30:
            raise ValueError("reference precision must be at least 30 digits")
        getcontext().prec = precision
        self.config = config
        self.rank = config.rank
        self.learning_rate = decimal_value(config.learning_rate)
        self.factor_regularization = decimal_value(config.factor_regularization)
        self.bias_regularization = decimal_value(config.bias_regularization)
        self.init_scale = decimal_value(config.init_scale)
        self.seed = int(config.seed)
        self.global_mean = (
            decimal_value(config.global_mean)
            if config.global_mean is not None
            else Decimal(0)
        )
        self.users: dict[str, ReferenceEntity] = {}
        self.items: dict[str, ReferenceEntity] = {}
        self.seen_pairs: set[tuple[str, str]] = set()
        self.records: list[tuple[str, str, Decimal]] = []
        self.sequence = 0

    def initial_factors(self, entity_id: str, side: str) -> list[Decimal]:
        salt = USER_SALT if side == "user" else ITEM_SALT
        state = (stable_hash64(entity_id) ^ (self.seed & ((1 << 64) - 1)) ^ salt) & (
            (1 << 64) - 1
        )
        denominator = Decimal(1 << 64)
        factors: list[Decimal] = []
        for _ in range(self.rank):
            state = (state * LCG_MULTIPLIER + LCG_INCREMENT) & ((1 << 64) - 1)
            unit = Decimal(state) / denominator
            factors.append(self.init_scale * (Decimal(2) * unit - Decimal(1)))
        return factors

    def _user(self, entity_id: str) -> ReferenceEntity:
        entity = self.users.get(entity_id)
        if entity is None:
            entity = ReferenceEntity(
                entity_id=entity_id,
                factors=self.initial_factors(entity_id, "user"),
            )
            self.users[entity_id] = entity
        return entity

    def _item(self, entity_id: str) -> ReferenceEntity:
        entity = self.items.get(entity_id)
        if entity is None:
            entity = ReferenceEntity(
                entity_id=entity_id,
                factors=self.initial_factors(entity_id, "item"),
            )
            self.items[entity_id] = entity
        return entity

    def predict_decimal(self, user_id: str, item_id: str) -> Decimal:
        user = self.users.get(user_id)
        item = self.items.get(item_id)
        score = self.global_mean
        if user is not None:
            score += user.bias
        if item is not None:
            score += item.bias
        if user is not None and item is not None:
            score += sum(
                (left * right for left, right in zip(user.factors, item.factors)),
                Decimal(0),
            )
        return score

    def apply(self, record: RatingRecord | dict[str, Any] | tuple[Any, ...]) -> dict[str, Any]:
        if isinstance(record, RatingRecord):
            parsed = record
        elif isinstance(record, dict):
            parsed = RatingRecord(
                user_id=canonical_entity_id(record.get("user_id", record.get("user", ""))),
                item_id=canonical_entity_id(record.get("item_id", record.get("item", ""))),
                rating=float(record.get("rating", record.get("score"))),
            )
        else:
            parsed = RatingRecord(
                user_id=canonical_entity_id(record[0]),
                item_id=canonical_entity_id(record[1]),
                rating=float(record[2]),
            )
        user_id = canonical_entity_id(parsed.user_id)
        item_id = canonical_entity_id(parsed.item_id)
        if not user_id or not item_id or not math.isfinite(float(parsed.rating)):
            return {"accepted": False, "invalid": True, "sequence": self.sequence}
        rating = decimal_value(parsed.rating)
        key = (user_id, item_id)
        if key in self.seen_pairs:
            return {"accepted": False, "duplicate": True, "sequence": self.sequence}

        if self.config.global_mean is None:
            self.global_mean += (rating - self.global_mean) / Decimal(self.sequence + 1)

        user = self._user(user_id)
        item = self._item(item_id)
        score_before = self.predict_decimal(user_id, item_id)
        residual = rating - score_before
        user_before = [value for value in user.factors]
        item_before = [value for value in item.factors]
        for k in range(self.rank):
            user_value = user_before[k]
            item_value = item_before[k]
            user.factors[k] = user_value + self.learning_rate * (
                residual * item_value - self.factor_regularization * user_value
            )
            item.factors[k] = item_value + self.learning_rate * (
                residual * user_value - self.factor_regularization * item_value
            )
        user.bias = user.bias + self.learning_rate * (
            residual - self.bias_regularization * user.bias
        )
        item.bias = item.bias + self.learning_rate * (
            residual - self.bias_regularization * item.bias
        )
        user.version += 1
        item.version += 1
        user.update_count += 1
        item.update_count += 1
        self.sequence += 1
        self.seen_pairs.add(key)
        self.records.append((user_id, item_id, rating))
        score_after = self.predict_decimal(user_id, item_id)
        return {
            "accepted": True,
            "duplicate": False,
            "sequence": self.sequence,
            "user_id": user_id,
            "item_id": item_id,
            "rating": float(rating),
            "global_mean": float(self.global_mean),
            "score_before": float(score_before),
            "score_after": float(score_after),
            "residual": float(residual),
            "user_version": user.version,
            "item_version": item.version,
            "user_factor": [float(value) for value in user.factors],
            "item_factor": [float(value) for value in item.factors],
        }

    def objective(self) -> dict[str, float]:
        data_loss = Decimal(0)
        for user_id, item_id, rating in self.records:
            error = rating - self.predict_decimal(user_id, item_id)
            data_loss += Decimal(0.5) * error * error
        user_factor_sq = sum(
            (value * value for entity in self.users.values() for value in entity.factors),
            Decimal(0),
        )
        item_factor_sq = sum(
            (value * value for entity in self.items.values() for value in entity.factors),
            Decimal(0),
        )
        user_bias_sq = sum((entity.bias * entity.bias for entity in self.users.values()), Decimal(0))
        item_bias_sq = sum((entity.bias * entity.bias for entity in self.items.values()), Decimal(0))
        factor_reg = Decimal(0.5) * self.factor_regularization * (user_factor_sq + item_factor_sq)
        bias_reg = Decimal(0.5) * self.bias_regularization * (user_bias_sq + item_bias_sq)
        regularization = factor_reg + bias_reg
        return {
            "data_loss": float(data_loss),
            "factor_regularization": float(factor_reg),
            "bias_regularization": float(bias_reg),
            "regularization": float(regularization),
            "total_objective": float(data_loss + regularization),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "model_version": self.sequence,
            "global_mean": float(self.global_mean),
            "users": {
                entity_id: {
                    "factor": [float(value) for value in entity.factors],
                    "bias": float(entity.bias),
                    "version": entity.version,
                    "update_count": entity.update_count,
                }
                for entity_id, entity in self.users.items()
            },
            "items": {
                entity_id: {
                    "factor": [float(value) for value in entity.factors],
                    "bias": float(entity.bias),
                    "version": entity.version,
                    "update_count": entity.update_count,
                }
                for entity_id, entity in self.items.items()
            },
            "objective": self.objective(),
        }
