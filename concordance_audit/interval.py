"""Deterministic sample-bootstrap percentile intervals."""

from __future__ import annotations

import random
from typing import Sequence

from .engine import count_pair_tally
from .model import Interval, Record, ScoreDirection


def _percentile_linear(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot percentile an empty sample")
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * probability
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - fraction)
        + sorted_values[upper_index] * fraction
    )


def sample_bootstrap_interval(
    records: Sequence[Record],
    *,
    confidence_level: float = 0.95,
    bootstrap_samples: int = 1000,
    seed: int = 50063,
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    score_tie_tolerance: float = 0.0,
) -> Interval:
    """Bootstrap unique samples with replacement and recompute the index.

    Resampled draws are passed directly to pair counting so a selected sample
    remains one bootstrap draw rather than being collapsed by identity
    normalization. The RNG seed and linear percentile convention make output
    deterministic across processes and input shard order.
    """

    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be strictly between 0 and 1")
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    if bootstrap_samples == 0 or not records:
        return Interval(
            method="sample_bootstrap_percentile",
            confidence_level=confidence_level,
            lower=None,
            upper=None,
            bootstrap_samples=bootstrap_samples,
            valid_bootstrap_samples=0,
            seed=seed,
            details={"resample": "records_with_replacement", "status": "disabled_or_empty"},
        )

    rng = random.Random(seed)
    indices = list(range(len(records)))
    bootstrap_indices: list[float] = []

    for _ in range(bootstrap_samples):
        draws = [records[rng.choice(indices)] for _ in range(len(records))]
        tally = count_pair_tally(
            draws,
            score_direction=score_direction,
            score_tie_tolerance=score_tie_tolerance,
        )
        value = tally.index()
        if value is not None:
            bootstrap_indices.append(value)

    valid_count = len(bootstrap_indices)
    if valid_count == 0:
        return Interval(
            method="sample_bootstrap_percentile",
            confidence_level=confidence_level,
            lower=None,
            upper=None,
            bootstrap_samples=bootstrap_samples,
            valid_bootstrap_samples=0,
            seed=seed,
            details={"resample": "records_with_replacement", "status": "no_comparable_pairs"},
        )

    bootstrap_indices.sort()
    tail = (1.0 - confidence_level) / 2.0
    lower = _percentile_linear(bootstrap_indices, tail)
    upper = _percentile_linear(bootstrap_indices, 1.0 - tail)

    return Interval(
        method="sample_bootstrap_percentile",
        confidence_level=confidence_level,
        lower=lower,
        upper=upper,
        bootstrap_samples=bootstrap_samples,
        valid_bootstrap_samples=valid_count,
        seed=seed,
        details={
            "resample": "records_with_replacement",
            "percentile": "linear_inclusive",
            "bootstrap_sample_count": len(records),
        },
    )
