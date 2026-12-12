"""Deterministic Moran significance under spatial randomization."""

from __future__ import annotations

import itertools
import math
from typing import Mapping

from .moran import compute_moran


STATUS_ZH = {
    "empty_grid": "空网格",
    "single_cell": "单点",
    "constant_values": "常量网格",
    "missing_only": "全部格缺失",
    "no_valid_adjacency": "无有效邻接",
    "not_estimable": "显著性无法估计",
    "small_sample": "样本过小，显著性无法估计",
    "not_significant": "不显著",
    "significant_positive": "显著正空间自相关",
    "significant_negative": "显著负空间自相关",
}


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def analytic_randomization(
    values: list[float],
    weights: Mapping[tuple[int, int], float],
    observed_i: float,
    alpha: float,
) -> dict[str, object]:
    n = len(values)
    centered_mean = math.fsum(values) / n
    centered = [value - centered_mean for value in values]
    denominator = math.fsum(z * z for z in centered)
    s0 = math.fsum(weights.values())

    if n < 4 or denominator == 0.0 or s0 == 0.0:
        return {
            "method": "analytic_randomization",
            "status_code": "small_sample" if n in {2, 3} else "not_estimable",
            "status_zh": STATUS_ZH["small_sample" if n in {2, 3} else "not_estimable"],
            "alpha": alpha,
            "expected_i": -1.0 / (n - 1) if n > 1 else None,
            "z_score": None,
            "p_value_two_sided": None,
            "variance": None,
            "reason": "analytic moments require at least four nonconstant valid cells",
        }

    row_sums = [0.0] * n
    column_sums = [0.0] * n
    for (source, target), weight in weights.items():
        row_sums[source] += weight
        column_sums[target] += weight

    unordered_pairs = {(min(source, target), max(source, target)) for source, target in weights}
    s1 = math.fsum(
        (weights.get((left, right), 0.0) + weights.get((right, left), 0.0)) ** 2
        for left, right in unordered_pairs
    )
    s2 = math.fsum(
        (row_sums[index] + column_sums[index]) ** 2 for index in range(n)
    )
    fourth_sum = math.fsum(z**4 for z in centered)
    b2 = n * fourth_sum / (denominator * denominator)
    return analytic_moment_report(
        n=n,
        s0=s0,
        s1=s1,
        s2=s2,
        b2=b2,
        observed_i=observed_i,
        alpha=alpha,
    )


def analytic_moment_report(
    *,
    n: int,
    s0: float,
    s1: float,
    s2: float,
    b2: float,
    observed_i: float,
    alpha: float,
) -> dict[str, object]:
    expected_i = -1.0 / (n - 1)
    numerator = n * (
        (n * n - 3 * n + 3) * s1 - n * s2 + 3.0 * s0 * s0
    ) - b2 * (
        (n * n - n) * s1 - 2.0 * n * s2 + 6.0 * s0 * s0
    )
    denominator_variance = (n - 1) * (n - 2) * (n - 3) * s0 * s0
    variance = numerator / denominator_variance - expected_i * expected_i
    if variance < 0.0 and variance > -1e-12 * max(1.0, abs(expected_i**2)):
        variance = 0.0

    if variance <= 0.0:
        return {
            "method": "analytic_randomization",
            "status_code": "not_estimable",
            "status_zh": STATUS_ZH["not_estimable"],
            "alpha": alpha,
            "expected_i": expected_i,
            "z_score": None,
            "p_value_two_sided": None,
            "variance": variance,
            "s0": s0,
            "s1": s1,
            "s2": s2,
            "b2": b2,
            "reason": "randomization variance is non-positive",
        }

    standard_error = math.sqrt(variance)
    z_score = (observed_i - expected_i) / standard_error
    p_value = _normal_two_sided_p(z_score)
    if p_value < alpha:
        status_code = "significant_positive" if z_score > 0 else "significant_negative"
    else:
        status_code = "not_significant"

    return {
        "method": "analytic_randomization",
        "status_code": status_code,
        "status_zh": STATUS_ZH[status_code],
        "alpha": alpha,
        "expected_i": expected_i,
        "z_score": z_score,
        "p_value_two_sided": p_value,
        "variance": variance,
        "standard_error": standard_error,
        "s0": s0,
        "s1": s1,
        "s2": s2,
        "b2": b2,
    }


def exact_permutation(
    values: list[float],
    weights: Mapping[tuple[int, int], float],
    observed_i: float,
    alpha: float,
) -> dict[str, object]:
    n = len(values)
    permutations = list(set(itertools.permutations(values)))
    statistics: list[float] = []
    for permutation in permutations:
        result = compute_moran(list(permutation), weights)
        if result.value is not None:
            statistics.append(result.value)

    if not statistics:
        return {
            "method": "exact_permutation",
            "status_code": "not_estimable",
            "status_zh": STATUS_ZH["not_estimable"],
            "alpha": alpha,
            "permutation_count": 0,
            "p_value_two_sided": None,
        }

    center = math.fsum(statistics) / len(statistics)
    observed_deviation = abs(observed_i - center)
    extreme_count = sum(
        abs(statistic - center) >= observed_deviation - 1e-12
        for statistic in statistics
    )
    p_value = extreme_count / len(statistics)
    variance = math.fsum((statistic - center) ** 2 for statistic in statistics) / len(
        statistics
    )
    standard_error = math.sqrt(variance) if variance > 0 else None
    z_score = (
        (observed_i - center) / standard_error
        if standard_error is not None and standard_error > 0
        else None
    )

    if p_value < alpha:
        status_code = (
            "significant_positive"
            if observed_i >= center
            else "significant_negative"
        )
    else:
        status_code = "not_significant"

    return {
        "method": "exact_permutation",
        "status_code": status_code,
        "status_zh": STATUS_ZH[status_code],
        "alpha": alpha,
        "expected_i": center,
        "z_score": z_score,
        "p_value_two_sided": p_value,
        "variance": variance,
        "standard_error": standard_error,
        "permutation_count": len(statistics),
        "extreme_permutation_count": extreme_count,
    }


def significance_report(
    values: list[float],
    weights: Mapping[tuple[int, int], float],
    observed_i: float,
    options: object,
) -> dict[str, object]:
    alpha = float(getattr(options, "alpha", 0.05))
    method = str(getattr(options, "significance_method", "auto"))
    limit = int(getattr(options, "exact_permutation_limit", 8))
    if method in {"auto", "exact_permutation"} and len(values) <= limit:
        return exact_permutation(values, weights, observed_i, alpha)
    report = analytic_randomization(values, weights, observed_i, alpha)
    if method == "exact_permutation":
        report["requested_method"] = "exact_permutation"
        report["fallback_reason"] = (
            f"n={len(values)} exceeds exhaustive permutation limit {limit}; "
            "using deterministic analytic randomization moments"
        )
    elif method == "auto":
        report["selection"] = (
            f"n={len(values)} exceeds exact permutation limit {limit}; "
            "using deterministic analytic randomization moments"
        )
    return report
