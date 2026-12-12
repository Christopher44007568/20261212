"""Independent high-precision circular reference used by the tests.

The production hot path uses binary floating point and exact integer bucket
counts.  This oracle uses 80-digit Decimal arithmetic and Taylor series for
trigonometry and atan2, so scalar agreements are checked independently.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Any


getcontext().prec = 80

PI = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
)
TWO = Decimal(2)
THREE_SIXTY = Decimal(360)
ONE_EIGHTY = Decimal(180)
EPS = Decimal("1e-70")


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        # str(float) gives the shortest decimal literal that rounds to it.
        return Decimal(str(value))
    return Decimal(str(value))


def sin_decimal(x: Decimal) -> Decimal:
    term = x
    total = x
    n = 1
    while abs(term) > EPS:
        term *= -(x * x) / (Decimal(2 * n) * Decimal(2 * n + 1))
        total += term
        n += 1
    return total


def cos_decimal(x: Decimal) -> Decimal:
    term = Decimal(1)
    total = Decimal(1)
    n = 0
    while abs(term) > EPS:
        term *= -(x * x) / (Decimal(2 * n + 1) * Decimal(2 * n + 2))
        total += term
        n += 1
    return total


def atan_series(x: Decimal) -> Decimal:
    term = x
    total = x
    k = 1
    while abs(term) > EPS:
        term = (-term * x * x) * Decimal(2 * k - 1) / Decimal(2 * k + 1)
        total += term
        k += 1
    return total


def atan_decimal(x: Decimal) -> Decimal:
    if x == 0:
        return Decimal(0)
    if x < 0:
        return -atan_decimal(-x)
    if x > 1:
        return PI / TWO - atan_decimal(Decimal(1) / x)
    if x > Decimal("0.5"):
        reduced = (x - Decimal(1)) / (x + Decimal(1))
        return PI / Decimal(4) + atan_decimal(reduced)
    return atan_series(x)


def atan2_decimal(y: Decimal, x: Decimal) -> Decimal:
    if x > 0:
        return atan_decimal(y / x)
    if x < 0:
        if y >= 0:
            return PI + atan_decimal(y / x)
        return -PI + atan_decimal(y / x)
    if y > 0:
        return PI / TWO
    if y < 0:
        return -PI / TWO
    return Decimal(0)


def decimal_circular_reference(angles: list[Any], unit: str = "degree") -> dict[str, Decimal]:
    """Return the Decimal resultant length and circular mean direction."""
    buckets: dict[Decimal, int] = {}
    count = 0

    for raw in angles:
        angle = _decimal(raw)
        if unit == "radian":
            angle = angle * ONE_EIGHTY / PI
        direction = angle % THREE_SIXTY
        if direction == THREE_SIXTY:
            direction = Decimal(0)
        buckets[direction] = buckets.get(direction, 0) + 1
        count += 1

    sine_sum = Decimal(0)
    cosine_sum = Decimal(0)
    for direction, weight in buckets.items():
        radians = direction * PI / ONE_EIGHTY
        weight_decimal = Decimal(weight)
        sine_sum += weight_decimal * sin_decimal(radians)
        cosine_sum += weight_decimal * cos_decimal(radians)

    resultant_squared = cosine_sum * cosine_sum + sine_sum * sine_sum
    resultant_length = resultant_squared.sqrt() / Decimal(count)
    mean_radians = atan2_decimal(sine_sum, cosine_sum)
    mean_degrees = (mean_radians * ONE_EIGHTY / PI) % THREE_SIXTY
    if mean_degrees == THREE_SIXTY:
        mean_degrees = Decimal(0)

    return {
        "n": Decimal(count),
        "resultant_length": resultant_length,
        "mean_direction_degrees": mean_degrees,
        "sine_sum": sine_sum,
        "cosine_sum": cosine_sum,
    }
