"""Global Moran's I over the exact merged weight entries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class MoranResult:
    value: float | None
    n: int
    mean: float | None
    denominator: float | None
    numerator: float | None
    weight_sum: float | None
    used_weight_entries: int
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "value": self.value,
            "n": self.n,
            "mean": self.mean,
            "centered_sum_of_squares": self.denominator,
            "weighted_cross_product": self.numerator,
            "weight_sum_s0": self.weight_sum,
            "used_weight_entries": self.used_weight_entries,
            "formula": "n / S0 * sum(w_ij z_i z_j) / sum(z_i^2)",
            "reason": self.reason,
        }


def compute_moran(values: list[float], weights: Mapping[tuple[int, int], float]) -> MoranResult:
    n = len(values)
    if n == 0:
        return MoranResult(None, 0, None, None, None, None, 0, "empty_valid_grid")

    mean = math.fsum(values) / n
    centered = [value - mean for value in values]
    denominator = math.fsum(z * z for z in centered)
    usable_weights = {
        key: weight for key, weight in weights.items() if key[0] != key[1]
    }
    weight_sum = math.fsum(usable_weights.values())

    if denominator == 0.0:
        return MoranResult(
            None,
            n,
            mean,
            denominator,
            None,
            weight_sum,
            len(usable_weights),
            "constant_values_have_zero_variance",
        )
    if weight_sum == 0.0:
        return MoranResult(
            None,
            n,
            mean,
            denominator,
            None,
            weight_sum,
            len(usable_weights),
            "adjacency_weight_sum_is_zero",
        )

    numerator = math.fsum(
        weight * centered[source] * centered[target]
        for (source, target), weight in usable_weights.items()
    )
    value = n * numerator / (weight_sum * denominator)
    return MoranResult(
        value=value,
        n=n,
        mean=mean,
        denominator=denominator,
        numerator=numerator,
        weight_sum=weight_sum,
        used_weight_entries=len(usable_weights),
    )


def high_precision_moran_fraction(
    values: list[float],
    weights: Mapping[tuple[int, int], float],
) -> tuple[float, float, float, float]:
    """Exact binary-float oracle used by differential tests."""
    from fractions import Fraction

    fractions = [Fraction(value) for value in values]
    n = len(fractions)
    mean = sum(fractions, Fraction(0)) / n
    centered = [value - mean for value in fractions]
    denominator = sum((z * z for z in centered), Fraction(0))
    weight_sum = sum((Fraction(weight) for weight in weights.values()), Fraction(0))
    numerator = sum(
        (
            Fraction(weight) * centered[source] * centered[target]
            for (source, target), weight in weights.items()
            if source != target
        ),
        Fraction(0),
    )
    moran = n * numerator / (weight_sum * denominator)
    return float(moran), float(mean), float(denominator), float(numerator)
