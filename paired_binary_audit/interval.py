"""Confidence intervals for paired binary differences.

The primary interval is Tango's score interval for the difference between
two paired binary marginal proportions.  With orientation ``B - A``, let
``up`` be ``A=0, B=1`` and ``down`` be ``A=1, B=0``.  Then
``K = up - down`` and the observed difference is ``K / n``.

The score inversion used here is the closed form obtained from

``(K/n - delta)^2 = z^2 * ((m/n - delta^2) / n)``,

where ``m = up + down`` is the number of discordant pairs.  Decimal
arithmetic keeps the frozen reference values independent of binary64
rounding in the counting path.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Any, Mapping, Optional

getcontext().prec = 90

_Z_VALUES = {
    0.90: Decimal("1.644853626951472227343613926704654417"),
    0.95: Decimal("1.9599639845400542355245942126741556702975476101230"),
    0.99: Decimal("2.575829303548900455337594282771873738"),
    0.999: Decimal("3.290526731491894517972492541553901101"),
}


def z_value(confidence: float) -> Decimal:
    """Return the two-sided normal quantile for a supported confidence."""
    key = float(confidence)
    for level, value in _Z_VALUES.items():
        if abs(key - level) < 1e-12:
            return value
    # The project contract and frozen cases use 95%.  Keep an explicit,
    # small interpolation-free error rather than silently changing the
    # reference definition.
    raise ValueError(f"unsupported confidence level: {confidence!r}")


def tango_score_interval(
    counts: Mapping[str, int],
    confidence: float = 0.95,
) -> Optional[dict[str, Any]]:
    """Compute the Tango score interval for ``p_B - p_A``.

    Returns ``None`` when there are no valid pairs.
    """
    valid = int(counts["valid_pairs"])
    if valid == 0:
        return None

    up = int(counts.get("a0_b1_increase", counts.get("a0_b1", 0)))
    down = int(counts.get("a1_b0_decrease", counts.get("a1_b0", 0)))
    discordant = int(counts.get("discordant_pairs", up + down))

    n = Decimal(valid)
    m = Decimal(discordant)
    k = Decimal(up - down)
    z = z_value(confidence)
    z2 = z * z

    observed_delta = k / n
    discordant_rate = m / n
    # This is nonnegative because K^2 <= m*n for binary paired cells.
    score_radicand = n * (discordant_rate - observed_delta * observed_delta) + z2 * discordant_rate
    root = score_radicand.sqrt()
    denominator = n + z2

    lower = (k - z * root) / denominator
    upper = (k + z * root) / denominator

    # Guard only against decimal rounding at the mathematical boundaries.
    if lower < -Decimal(1):
        lower = -Decimal(1)
    if upper > Decimal(1):
        upper = Decimal(1)
    if lower > upper:
        lower, upper = upper, lower

    return {
        "method": "tango_score_paired_difference",
        "confidence": confidence,
        "orientation": "B_minus_A",
        "point_estimate": float(observed_delta),
        "lower": float(lower),
        "upper": float(upper),
        "high_precision_point": format(observed_delta, "f"),
        "high_precision_lower": format(lower, "f"),
        "high_precision_upper": format(upper, "f"),
        "z": float(z),
    }


def interval_for_report(report_counts: Mapping[str, int], confidence: float = 0.95) -> Optional[dict[str, Any]]:
    return tango_score_interval(report_counts, confidence=confidence)
