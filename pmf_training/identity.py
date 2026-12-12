"""Stable identity and deterministic initialization helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

UINT64_MASK = (1 << 64) - 1
FNV_OFFSET_64 = 0xCBF29CE484222325
FNV_PRIME_64 = 0x100000001B3
LCG_MULTIPLIER = 6364136223846793005
LCG_INCREMENT = 1442695040888963407
USER_SALT = 0x9E3779B97F4A7C15
ITEM_SALT = 0xD1B54A32D192ED03


def canonical_entity_id(value: object) -> str:
    """Convert input identifiers to one stable string identity.

    Numeric integral values normalize to their integer spelling so JSON ``1`` and
    CSV/string ``"1"`` address the same entity.  ``None`` and empty strings are
    both represented by the invalid empty identity.
    """

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def stable_hash64(text: str) -> int:
    """Return the deterministic FNV-1a 64-bit hash of UTF-8 text."""

    result = FNV_OFFSET_64
    for byte in text.encode("utf-8"):
        result ^= byte
        result = (result * FNV_PRIME_64) & UINT64_MASK
    return result


def deterministic_factors(
    entity_id: str,
    *,
    side: str,
    rank: int,
    seed: int,
    init_scale: float,
) -> list[float]:
    """Generate reproducible initial latent factors.

    The integer LCG sequence is mirrored by the native kernel's fallback tests and
    by the high-precision reference.  Only entities that actually occur in a
    rating receive state.
    """

    salt = USER_SALT if side == "user" else ITEM_SALT
    state = (stable_hash64(entity_id) ^ (int(seed) & UINT64_MASK) ^ salt) & UINT64_MASK
    factors: list[float] = []
    for _ in range(rank):
        state = (state * LCG_MULTIPLIER + LCG_INCREMENT) & UINT64_MASK
        unit = state / float(1 << 64)
        factors.append(init_scale * (2.0 * unit - 1.0))
    return factors


def pair_identity(user_id: str, item_id: str) -> tuple[str, str]:
    return canonical_entity_id(user_id), canonical_entity_id(item_id)


def vector_dot(left: Sequence[float], right: Sequence[float]) -> float:
    total = 0.0
    for left_value, right_value in zip(left, right):
        total += left_value * right_value
    return total


def normalized_relative_diff(actual: float, expected: float) -> float:
    scale = max(abs(actual), abs(expected), 1.0)
    return abs(actual - expected) / scale
