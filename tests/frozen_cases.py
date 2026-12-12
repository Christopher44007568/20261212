"""Deterministic scenarios aligned to artifacts/frozen-reference-report.json.

The random shard fixture was selected so its exact integer pair counts and
80-digit rational index match the archived high-precision reference. The
scenarios are also shuffled and split to exercise shard reorder invariance.
"""

from __future__ import annotations

import random

from concordance_audit.model import Record
from tests.reference import (
    all_censored_records,
    direction_reversed_records,
    mixed_ties_tail_records,
    same_time_event_censor_tied_records,
    simultaneous_events_records,
)


def random_tied_shard_records() -> list[Record]:
    """Build the fixed 240-record random tied/shard cohort."""

    time_rng = random.Random(3217)
    times = [float(time_rng.randint(1, 8)) for _ in range(240)]
    events = [time_rng.random() > 0.32 for _ in range(240)]

    score_rng = random.Random(2750)
    scores = [round(score_rng.uniform(-2.0, 2.0), 2) for _ in range(240)]

    return [
        Record(f"random-shard-u{i:03d}", times[i], events[i], scores[i])
        for i in range(240)
    ]


def triplicated_reordered_records() -> tuple[list[Record], list[Record]]:
    """Return raw triplicated rows and the six unique canonical samples."""

    unique = mixed_ties_tail_records()
    raw: list[Record] = []
    for record in unique:
        raw.extend([record, record, record])
    random.Random(630063).shuffle(raw)
    return raw, unique


def frozen_case_records() -> dict[str, list[Record]]:
    raw_triplicated, _ = triplicated_reordered_records()
    return {
        "all_censored": all_censored_records(),
        "simultaneous_events": simultaneous_events_records(),
        "same_time_event_censor_and_tied_score": same_time_event_censor_tied_records(),
        "mixed_ties_and_tail": mixed_ties_tail_records(),
        "direction_reversed_cohort": direction_reversed_records(),
        "random_tied_shard_cohort": random_tied_shard_records(),
        "triplicated_reordered_identities": raw_triplicated,
    }
