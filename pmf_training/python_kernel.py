"""Pure-Python implementation with the same update order as the C kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(slots=True)
class PythonUpdateInfo:
    score_before: float
    score_after: float
    residual: float
    user_factor_norm_before: float
    item_factor_norm_before: float
    user_version: int
    item_version: int
    user_count: int
    item_count: int


@dataclass(slots=True)
class _Entity:
    factors: list[float]
    bias: float
    version: int
    update_count: int


class PythonKernel:
    backend = "python-float64"

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.users: list[_Entity] = []
        self.items: list[_Entity] = []

    def close(self) -> None:
        self.users.clear()
        self.items.clear()

    @property
    def user_count(self) -> int:
        return len(self.users)

    @property
    def item_count(self) -> int:
        return len(self.items)

    def add_user(self, factors: list[float], bias: float, version: int, update_count: int) -> int:
        index = len(self.users)
        self.users.append(_Entity(list(factors), float(bias), int(version), int(update_count)))
        return index

    def add_item(self, factors: list[float], bias: float, version: int, update_count: int) -> int:
        index = len(self.items)
        self.items.append(_Entity(list(factors), float(bias), int(version), int(update_count)))
        return index

    def get_user(self, index: int) -> tuple[list[float], float, int, int]:
        entity = self.users[index]
        return list(entity.factors), entity.bias, entity.version, entity.update_count

    def get_item(self, index: int) -> tuple[list[float], float, int, int]:
        entity = self.items[index]
        return list(entity.factors), entity.bias, entity.version, entity.update_count

    def predict(self, user_index: int, item_index: int, global_mean: float) -> float:
        user = self.users[user_index]
        item = self.items[item_index]
        dot = math.fsum(
            user_value * item_value
            for user_value, item_value in zip(user.factors, item.factors)
        )
        return global_mean + user.bias + item.bias + dot

    def update(
        self,
        user_index: int,
        item_index: int,
        rating: float,
        global_mean: float,
        learning_rate: float,
        factor_regularization: float,
        bias_regularization: float,
        *,
        return_factors: bool = False,
    ) -> tuple[PythonUpdateInfo, list[float] | None, list[float] | None]:
        user = self.users[user_index]
        item = self.items[item_index]
        score_before = self.predict(user_index, item_index, global_mean)
        residual = rating - score_before
        user_norm_before = math.fsum(value * value for value in user.factors)
        item_norm_before = math.fsum(value * value for value in item.factors)
        user_after = list(user.factors) if return_factors else None
        item_after = list(item.factors) if return_factors else None
        for k in range(self.rank):
            user_value = user.factors[k]
            item_value = item.factors[k]
            next_user = user_value + learning_rate * (
                residual * item_value - factor_regularization * user_value
            )
            next_item = item_value + learning_rate * (
                residual * user_value - factor_regularization * item_value
            )
            user.factors[k] = next_user
            item.factors[k] = next_item
            if user_after is not None:
                user_after[k] = next_user
            if item_after is not None:
                item_after[k] = next_item

        user_bias_before = user.bias
        item_bias_before = item.bias
        user.bias = user_bias_before + learning_rate * (
            residual - bias_regularization * user_bias_before
        )
        item.bias = item_bias_before + learning_rate * (
            residual - bias_regularization * item_bias_before
        )
        user.version += 1
        item.version += 1
        user.update_count += 1
        item.update_count += 1
        score_after = self.predict(user_index, item_index, global_mean)
        info = PythonUpdateInfo(
            score_before=score_before,
            score_after=score_after,
            residual=residual,
            user_factor_norm_before=user_norm_before,
            item_factor_norm_before=item_norm_before,
            user_version=user.version,
            item_version=item.version,
            user_count=len(self.users),
            item_count=len(self.items),
        )
        return info, user_after, item_after

    def regularization(
        self, factor_regularization: float, bias_regularization: float
    ) -> tuple[float, float, float]:
        user_factor_sq = math.fsum(
            value * value for entity in self.users for value in entity.factors
        )
        item_factor_sq = math.fsum(
            value * value for entity in self.items for value in entity.factors
        )
        user_bias_sq = math.fsum(entity.bias * entity.bias for entity in self.users)
        item_bias_sq = math.fsum(entity.bias * entity.bias for entity in self.items)
        factor_reg = 0.5 * factor_regularization * (user_factor_sq + item_factor_sq)
        bias_reg = 0.5 * bias_regularization * (user_bias_sq + item_bias_sq)
        return factor_reg, bias_reg, factor_reg + bias_reg

    def objective(
        self,
        records: list[tuple[int, int, float]],
        global_mean: float,
        factor_regularization: float,
        bias_regularization: float,
    ) -> tuple[float, float, float, float]:
        data_loss = 0.0
        for user_index, item_index, rating in records:
            score = self.predict(user_index, item_index, global_mean)
            error = rating - score
            data_loss += 0.5 * error * error
        factor_reg, bias_reg, regularization = self.regularization(
            factor_regularization, bias_regularization
        )
        return data_loss, factor_reg, bias_reg, data_loss + regularization
