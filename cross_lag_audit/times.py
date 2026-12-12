"""Exact timestamp normalization and common sampling-grid inference.

Numeric timestamps are converted through ``Decimal`` so decimal inputs such as
``0.1`` and ``0.5`` retain their intended scale.  The lag kernel then works on
integer tick coordinates.  A lag is therefore an offset in the common tick
grid, and ``lag_seconds`` is the physical duration represented by that offset.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from dataclasses import dataclass
from typing import Sequence

from .errors import TimeGridError


UNIT_SECONDS: dict[str, Decimal] = {
    "ns": Decimal("0.000000001"),
    "nanosecond": Decimal("0.000000001"),
    "nanoseconds": Decimal("0.000000001"),
    "us": Decimal("0.000001"),
    "µs": Decimal("0.000001"),
    "microsecond": Decimal("0.000001"),
    "microseconds": Decimal("0.000001"),
    "ms": Decimal("0.001"),
    "millisecond": Decimal("0.001"),
    "milliseconds": Decimal("0.001"),
    "s": Decimal("1"),
    "sec": Decimal("1"),
    "second": Decimal("1"),
    "seconds": Decimal("1"),
    "m": Decimal("60"),
    "min": Decimal("60"),
    "minute": Decimal("60"),
    "minutes": Decimal("60"),
    "h": Decimal("3600"),
    "hr": Decimal("3600"),
    "hour": Decimal("3600"),
    "hours": Decimal("3600"),
}

INT64_MAX = (1 << 63) - 1


def parse_decimal_time(value: object, time_unit: str = "s") -> Decimal:
    """Parse one timestamp and return its value in seconds."""

    if isinstance(value, bool):
        raise TimeGridError(f"boolean timestamp is not supported: {value!r}")

    unit = UNIT_SECONDS.get(str(time_unit).strip().lower())
    if unit is None:
        raise TimeGridError(f"unsupported time unit: {time_unit!r}")

    if isinstance(value, datetime):
        current = value
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        else:
            current = current.astimezone(timezone.utc)
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        delta = current - epoch
        return (
            Decimal(delta.days * 86400 + delta.seconds)
            + Decimal(delta.microseconds) / Decimal(1_000_000)
        )

    if isinstance(value, int):
        return Decimal(value) * unit

    if isinstance(value, float):
        if not math.isfinite(value):
            raise TimeGridError("timestamp must be finite")
        # repr(float) is the shortest decimal that round-trips the binary value.
        return Decimal(repr(value)) * unit

    if isinstance(value, Decimal):
        return value * unit

    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise TimeGridError("empty timestamp string")
        try:
            return Decimal(text) * unit
        except InvalidOperation:
            pass
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise TimeGridError(f"cannot parse timestamp {value!r}") from exc
        return parse_decimal_time(parsed, "s")

    raise TimeGridError(f"unsupported timestamp type {type(value).__name__}")


def decimal_to_fraction(value: Decimal) -> Fraction:
    return Fraction(value)


def _gcd_fraction(left: Fraction, right: Fraction) -> Fraction:
    return Fraction(
        math.gcd(left.numerator, right.numerator),
        math.lcm(left.denominator, right.denominator),
    )


def infer_tick_seconds(times_seconds: Sequence[Decimal]) -> Decimal:
    """Infer the common grid quantum from adjacent timestamp gaps.

    The gcd of rational gaps is the largest tick that divides every observed
    gap.  Using all streams together is what lets a 1-second log stream and a
    5-second metric stream share one identity coordinate.
    """

    ordered = sorted(times_seconds)
    gaps: list[Fraction] = []
    for previous, current in zip(ordered, ordered[1:]):
        gap = decimal_to_fraction(current - previous)
        if gap > 0:
            gaps.append(gap)

    if gaps:
        tick_fraction = gaps[0]
        for gap in gaps[1:]:
            tick_fraction = _gcd_fraction(tick_fraction, gap)
        return Decimal(tick_fraction.numerator) / Decimal(tick_fraction.denominator)

    if not ordered:
        return Decimal(1)

    # Every timestamp is identical.  Preserve the decimal precision visible in
    # the input so the physical meaning of an explicit integer lag remains
    # aligned with the supplied scale.
    representative = ordered[0]
    exponent = representative.as_tuple().exponent
    if isinstance(exponent, int) and exponent < 0:
        return Decimal(1).scaleb(exponent)
    return Decimal(1)


@dataclass(frozen=True)
class TimeGrid:
    mode: str
    tick_seconds: Decimal | None
    origin_seconds: Decimal | None

    def lag_seconds(self, lag: int) -> float | None:
        if self.tick_seconds is None:
            return None
        return float(Decimal(lag) * self.tick_seconds)

    def time_seconds(self, key: int) -> float | None:
        if self.tick_seconds is None or self.origin_seconds is None:
            return None
        return float(self.origin_seconds + Decimal(key) * self.tick_seconds)


def resolve_time_grid(
    all_times_seconds: Sequence[Decimal],
    *,
    tick_seconds: object | None = None,
) -> TimeGrid:
    """Resolve the common grid used by every stream in one scan."""

    combined = list(all_times_seconds)
    if not combined:
        return TimeGrid("timestamp", None, None)

    origin = min(combined)
    if tick_seconds is None or tick_seconds == "auto":
        tick = infer_tick_seconds(combined)
    else:
        tick = parse_decimal_time(tick_seconds, "s")
        if tick <= 0:
            raise TimeGridError("tick_seconds must be positive")

    return TimeGrid("timestamp", tick, origin)


def build_stream_keys(
    times_seconds: Sequence[Decimal],
    grid: TimeGrid,
) -> tuple[int, ...]:
    if grid.tick_seconds is None or grid.origin_seconds is None:
        raise TimeGridError("time grid has no tick")
    tick = grid.tick_seconds
    origin = grid.origin_seconds
    tick_integral = tick == tick.to_integral_value()
    origin_integral = origin == origin.to_integral_value()
    if tick_integral and origin_integral:
        tick_int = int(tick)
        origin_int = int(origin)
        keys: list[int] = []
        for timestamp in times_seconds:
            if timestamp != timestamp.to_integral_value():
                break
            offset = int(timestamp) - origin_int
            if offset % tick_int != 0:
                raise TimeGridError(
                    "timestamp is not on the common tick grid: "
                    f"time={timestamp}s, tick={tick}s"
                )
            key = offset // tick_int
            if key > INT64_MAX:
                raise TimeGridError("timestamp tick coordinate exceeds int64 range")
            keys.append(key)
        else:
            return tuple(keys)

    tick_fraction = decimal_to_fraction(grid.tick_seconds)
    origin_fraction = decimal_to_fraction(grid.origin_seconds)
    keys: list[int] = []
    for timestamp in times_seconds:
        offset = decimal_to_fraction(timestamp) - origin_fraction
        quotient = offset / tick_fraction
        if quotient.denominator != 1:
            raise TimeGridError(
                "timestamp is not on the common tick grid: "
                f"time={timestamp}s, tick={grid.tick_seconds}s"
            )
        key = int(quotient.numerator)
        if key > INT64_MAX:
            raise TimeGridError("timestamp tick coordinate exceeds int64 range")
        keys.append(key)
    return tuple(keys)
