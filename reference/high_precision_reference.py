"""Independent high-precision reference for paired binary audit.

This implementation deliberately uses a simple identity -> side -> values
dictionary and Decimal arithmetic.  It is the oracle used by the frozen
contract and randomized differential tests.
"""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

getcontext().prec = 100

Z_95 = Decimal("1.9599639845400542355245942126741556702975476101230")


def _decimal_interval(
    valid: int,
    up: int,
    down: int,
    discordant: int,
    z: Decimal = Z_95,
) -> dict[str, str]:
    n = Decimal(valid)
    m = Decimal(discordant)
    k = Decimal(up - down)
    z2 = z * z
    delta = k / n
    qd = m / n
    radicand = n * (qd - delta * delta) + z2 * qd
    root = radicand.sqrt()
    denominator = n + z2
    lower = (k - z * root) / denominator
    upper = (k + z * root) / denominator
    return {
        "point": format(delta, "f"),
        "lower": format(lower, "f"),
        "upper": format(upper, "f"),
    }


def brute_force_reference(events: Iterable[tuple[Any, int, Optional[int]]]) -> dict[str, Any]:
    """Compute the frozen report from canonical long events.

    Event tuple is ``(identity, side_code, value)`` with side 0 for A and
    side 1 for B.  ``value=None`` represents an empty side value.
    """
    observations: dict[Any, dict[int, list[Optional[int]]]] = defaultdict(
        lambda: {0: [], 1: []}
    )
    input_records = 0
    for identity, side, value in events:
        input_records += 1
        observations[identity][int(side)].append(value)

    valid = concordant = both_zero = both_one = up = down = 0
    one_sided = conflicts = anomalous = duplicates = duplicate_identities = 0
    anomalies: list[dict[str, Any]] = []
    first_anomaly_identity: Optional[Any] = None

    for identity in sorted(observations, key=lambda x: (0 if isinstance(x, (int, float)) and not isinstance(x, bool) else 1, str(x))):
        sides = observations[identity]
        values_by_side: dict[int, set[int]] = {}
        counts: dict[int, int] = {}
        redundant = 0
        for side in (0, 1):
            raw_values = [v for v in sides[side] if v is not None]
            distinct = set(raw_values)
            values_by_side[side] = distinct
            counts[side] = len(raw_values)
            redundant += max(0, len(raw_values) - len(distinct))

        duplicates += redundant
        if redundant:
            duplicate_identities += 1

        a_values = values_by_side[0]
        b_values = values_by_side[1]
        has_a = bool(a_values)
        has_b = bool(b_values)
        conflict_a = len(a_values) > 1
        conflict_b = len(b_values) > 1
        is_valid = has_a and has_b and len(a_values) == 1 and len(b_values) == 1

        if is_valid:
            a_value = next(iter(a_values))
            b_value = next(iter(b_values))
            valid += 1
            if a_value == b_value:
                concordant += 1
                if a_value == 0:
                    both_zero += 1
                else:
                    both_one += 1
            elif a_value == 0 and b_value == 1:
                up += 1
            else:
                down += 1
            continue

        anomalous += 1
        reasons = []
        if conflict_a:
            reasons.append("conflicting_duplicate_A")
            conflicts += 1
        if conflict_b:
            reasons.append("conflicting_duplicate_B")
            conflicts += 1
        if not has_a:
            reasons.append("missing_side_A")
        if not has_b:
            reasons.append("missing_side_B")
        if not conflict_a and not conflict_b and ((has_a and not has_b) or (has_b and not has_a)):
            one_sided += 1

        anomaly = {"identity": identity, "reasons": reasons}
        anomalies.append(anomaly)
        if first_anomaly_identity is None:
            first_anomaly_identity = identity

    discordant = up + down
    if valid == 0:
        direction = "empty"
    elif up > down:
        direction = "positive"
    elif down > up:
        direction = "negative"
    elif up > 0:
        direction = "balanced"
    else:
        direction = "stable"

    interval = _decimal_interval(valid, up, down, discordant) if valid else None
    return {
        "schema_version": "paired-binary-audit-frozen-reference/1",
        "input_records": input_records,
        "identity_count": len(observations),
        "valid_pairs": valid,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "both_zero_pairs": both_zero,
        "both_one_pairs": both_one,
        "a0_b1_increase": up,
        "a1_b0_decrease": down,
        "one_sided_missing_identities": one_sided,
        "conflicting_identities": conflicts,
        "anomalous_identities": anomalous,
        "duplicate_side_records": duplicates,
        "duplicate_identities": duplicate_identities,
        "direction": direction,
        "first_anomaly_identity": first_anomaly_identity,
        "anomalies": anomalies,
        "interval_decimal": interval,
    }


def reference_report(events: Iterable[tuple[Any, int, Optional[int]]]) -> dict[str, Any]:
    return brute_force_reference(events)


if __name__ == "__main__":
    # Quick self-check used by scripts/generate_frozen_reference.py.
    sample = [
        ("u-001", 0, 0), ("u-001", 1, 1),
        ("u-002", 0, 0), ("u-002", 1, 0),
    ]
    print(json.dumps(reference_report(sample), ensure_ascii=False, indent=2))
