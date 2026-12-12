"""Deterministic confidence labels and simple correlation inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3e-14
    tiny = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d

    for iteration in range(1, max_iterations + 1):
        m2 = 2.0 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c

        aa = -(a + iteration) * (qab + iteration) * x / (
            (a + m2) * (qap + m2)
        )
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return result


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    beta_prefix = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return beta_prefix * _beta_continued_fraction(a, b, x) / a
    return 1.0 - beta_prefix * _beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_two_sided_pvalue(r: float, n: int) -> float | None:
    if n <= 2:
        return None
    correlation = max(-1.0, min(1.0, r))
    if abs(correlation) >= 1.0:
        return 0.0
    degrees = n - 2
    t_statistic = abs(correlation) * math.sqrt(degrees / (1.0 - correlation * correlation))
    x = degrees / (degrees + t_statistic * t_statistic)
    return max(0.0, min(1.0, regularized_incomplete_beta(degrees / 2.0, 0.5, x)))


def _normal_ppf(probability: float) -> float:
    low, high = -12.0, 12.0
    for _ in range(80):
        middle = (low + high) / 2.0
        cdf = 0.5 * (1.0 + math.erf(middle / math.sqrt(2.0)))
        if cdf < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def fisher_confidence_interval(r: float, n: int, alpha: float) -> dict[str, float | None]:
    if n <= 3 or not math.isfinite(r):
        return {"lower": None, "upper": None, "method": "fisher_z"}
    r_clamped = max(-0.999999999999, min(0.999999999999, r))
    z = math.atanh(r_clamped)
    standard_error = 1.0 / math.sqrt(n - 3)
    critical = _normal_ppf(1.0 - alpha / 2.0)
    lower = math.tanh(z - critical * standard_error)
    upper = math.tanh(z + critical * standard_error)
    return {"lower": lower, "upper": upper, "method": "fisher_z"}


@dataclass(frozen=True)
class ConfidenceAssessment:
    confidence_status: str
    confidence_level: str
    state: str
    p_value: float | None
    significant: bool | None
    t_statistic: float | None
    degrees_of_freedom: int | None
    interval: dict[str, float | None]
    score: float

    def to_dict(self) -> dict[str, Any]:
        t_statistic = self.t_statistic
        if t_statistic is not None and not math.isfinite(t_statistic):
            t_statistic = None
        return {
            "confidence_status": self.confidence_status,
            "confidence_level": self.confidence_level,
            "state": self.state,
            "p_value": self.p_value,
            "significant": self.significant,
            "t_statistic": t_statistic,
            "degrees_of_freedom": self.degrees_of_freedom,
            "confidence_interval_95": self.interval,
            "score": self.score,
        }


def assess_lag(
    *,
    kernel_state: str,
    overlap_count: int,
    coefficient: float | None,
    alpha: float = 0.05,
) -> ConfidenceAssessment:
    if kernel_state != "ok" or coefficient is None or not math.isfinite(coefficient):
        level = "unavailable"
        return ConfidenceAssessment(
            confidence_status=level,
            confidence_level=level,
            state=kernel_state,
            p_value=None,
            significant=None,
            t_statistic=None,
            degrees_of_freedom=None,
            interval={"lower": None, "upper": None, "method": "fisher_z"},
            score=0.0,
        )

    p_value = student_t_two_sided_pvalue(coefficient, overlap_count)
    interval = fisher_confidence_interval(coefficient, overlap_count, alpha)
    significant = None if p_value is None else p_value < alpha
    t_statistic = None
    if overlap_count > 2 and abs(coefficient) < 1.0:
        df = overlap_count - 2
        t_statistic = abs(coefficient) * math.sqrt(df / (1.0 - coefficient * coefficient))
    elif overlap_count > 2:
        t_statistic = math.inf

    if overlap_count < 8:
        level = "low"
        state = "small_overlap"
    elif p_value is not None and p_value >= alpha:
        level = "low"
        state = "not_significant"
    elif overlap_count >= 30 and p_value is not None and p_value < 0.01 and abs(coefficient) >= 0.70:
        level = "high"
        state = "strong_significant"
    elif significant:
        level = "medium"
        state = "significant"
    else:
        level = "low"
        state = "not_significant"

    sample_score = min(1.0, overlap_count / 100.0)
    effect_score = abs(coefficient)
    significance_score = 0.0 if p_value is None else max(0.0, 1.0 - p_value)
    score = 0.4 * sample_score + 0.3 * effect_score + 0.3 * significance_score

    return ConfidenceAssessment(
        confidence_status=level,
        confidence_level=level,
        state=state,
        p_value=p_value,
        significant=significant,
        t_statistic=t_statistic,
        degrees_of_freedom=max(0, overlap_count - 2) if overlap_count >= 2 else None,
        interval=interval,
        score=score,
    )
