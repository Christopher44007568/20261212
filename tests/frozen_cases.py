"""Deterministic frozen scenarios for UID 5-0064.

Events are canonical long events: ``(identity, side_code, binary_value)``.
Side code 0 is A/before and 1 is B/after.  The event order is intentionally
not canonical in several cases; order independence is asserted separately.
"""

from __future__ import annotations

ALL_CONCORDANT = [
    ("u-001", 0, 0),
    ("u-001", 1, 0),
    ("u-002", 0, 1),
    ("u-002", 1, 1),
    ("u-003", 0, 0),
    ("u-003", 1, 0),
]

ALL_DISCORDANT_POSITIVE = [
    ("u-010", 1, 1),
    ("u-010", 0, 0),
    ("u-011", 0, 0),
    ("u-011", 1, 1),
    ("u-012", 1, 1),
    ("u-012", 0, 0),
    ("u-013", 0, 0),
    ("u-013", 1, 1),
]

EMPTY_PAIRS: list[tuple] = []

ONE_SIDED_MISSING = [
    ("u-004", 1, 1),
    ("u-001", 1, 1),
    ("u-003", 0, 0),
    ("u-002", 1, 1),
    ("u-001", 0, 1),
    ("u-002", 0, 0),
]

DUPLICATE_SUBMISSIONS = [
    # u-201: canonical (A=0,B=0), A submitted three times.
    ("u-201", 0, 0),
    ("u-201", 1, 0),
    ("u-201", 0, 0),
    ("u-201", 0, 0),
    # u-202: canonical (A=1,B=0), B submitted three times.
    ("u-202", 1, 0),
    ("u-202", 0, 1),
    ("u-202", 1, 0),
    ("u-202", 1, 0),
    # u-203: canonical (A=0,B=1), both sides submitted twice.
    ("u-203", 0, 0),
    ("u-203", 1, 1),
    ("u-203", 0, 0),
    ("u-203", 1, 1),
]

SHARD_RECONCILIATION = [
    # Valid concordant pairs.
    ("u-001", 0, 0), ("u-001", 1, 0),
    ("u-002", 0, 1), ("u-002", 1, 1),
    ("u-007", 0, 0), ("u-007", 1, 0),
    ("u-008", 0, 1), ("u-008", 1, 1),
    # Valid discordant pairs, two in each direction.
    ("u-003", 0, 0), ("u-003", 1, 1),
    ("u-004", 0, 1), ("u-004", 1, 0),
    ("u-005", 0, 0), ("u-005", 1, 1),
    ("u-006", 0, 1), ("u-006", 1, 0),
    # Exact duplicate side submissions.
    ("u-001", 0, 0),
    ("u-003", 1, 1),
    # Clean one-sided missing identities.
    ("u-009", 0, 1),
    ("u-010", 1, 0),
    # Same-side conflicting duplicate values.
    ("u-011", 0, 0), ("u-011", 0, 1), ("u-011", 1, 0),
    ("u-012", 1, 0), ("u-012", 1, 1), ("u-012", 0, 1),
]

CONFLICTING_DUPLICATE = [
    ("u-001", 0, 0),
    ("u-001", 0, 1),
    ("u-001", 1, 0),
]

FROZEN_CASES: dict[str, dict] = {
    "all_concordant": {
        "events": ALL_CONCORDANT,
        "expected": {
            "status": "complete",
            "valid_pairs": 3,
            "concordant_pairs": 3,
            "discordant_pairs": 0,
            "both_zero_pairs": 2,
            "both_one_pairs": 1,
            "a0_b1_increase": 0,
            "a1_b0_decrease": 0,
            "direction": "stable",
            "first_anomaly_identity": None,
            "interval_lower": 0.0,
            "interval_upper": 0.0,
        },
    },
    "all_discordant": {
        "events": ALL_DISCORDANT_POSITIVE,
        "expected": {
            "status": "complete",
            "valid_pairs": 4,
            "concordant_pairs": 0,
            "discordant_pairs": 4,
            "a0_b1_increase": 4,
            "a1_b0_decrease": 0,
            "direction": "positive",
            "first_anomaly_identity": None,
            "interval_point": 1.0,
            "interval_upper": 1.0,
        },
    },
    "empty_pairs": {
        "events": EMPTY_PAIRS,
        "expected": {
            "status": "empty",
            "valid_pairs": 0,
            "concordant_pairs": 0,
            "discordant_pairs": 0,
            "direction": "empty",
            "first_anomaly_identity": None,
            "interval": None,
        },
    },
    "one_sided_missing": {
        "events": ONE_SIDED_MISSING,
        "expected": {
            "status": "complete_with_anomalies",
            "valid_pairs": 2,
            "concordant_pairs": 1,
            "discordant_pairs": 1,
            "a0_b1_increase": 1,
            "a1_b0_decrease": 0,
            "one_sided_missing_identities": 2,
            "anomalous_identities": 2,
            "direction": "positive",
            "first_anomaly_identity": "u-003",
        },
    },
    "duplicate_submissions": {
        "events": DUPLICATE_SUBMISSIONS,
        "expected": {
            "status": "complete",
            "valid_pairs": 3,
            "concordant_pairs": 1,
            "discordant_pairs": 2,
            "a0_b1_increase": 1,
            "a1_b0_decrease": 1,
            "duplicate_side_records": 6,
            "duplicate_identities": 3,
            "anomalous_identities": 0,
            "direction": "balanced",
            "first_anomaly_identity": None,
        },
    },
    "out_of_order_shards": {
        "events": SHARD_RECONCILIATION,
        "expected": {
            "status": "complete_with_anomalies",
            "valid_pairs": 8,
            "concordant_pairs": 4,
            "discordant_pairs": 4,
            "both_zero_pairs": 2,
            "both_one_pairs": 2,
            "a0_b1_increase": 2,
            "a1_b0_decrease": 2,
            "one_sided_missing_identities": 2,
            "conflicting_identities": 2,
            "anomalous_identities": 4,
            "duplicate_side_records": 2,
            "duplicate_identities": 2,
            "direction": "balanced",
            "first_anomaly_identity": "u-009",
        },
    },
    "conflicting_duplicate": {
        "events": CONFLICTING_DUPLICATE,
        "expected": {
            "status": "no_valid_pairs_with_anomalies",
            "valid_pairs": 0,
            "conflicting_identities": 1,
            "anomalous_identities": 1,
            "direction": "empty",
            "first_anomaly_identity": "u-001",
            "interval": None,
        },
    },
}
