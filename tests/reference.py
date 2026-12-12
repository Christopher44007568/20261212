"""Independent O(n²) reference used by contract tests and frozen checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from concordance_audit.model import PairRelation, PairTally, Record, ScoreDirection, directional_score


ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_FROZEN_REPORT = ROOT / "artifacts" / "frozen-reference-report.json"


def archived_frozen_cases() -> dict[str, Any]:
    return json.loads(ARCHIVED_FROZEN_REPORT.read_text(encoding="utf-8"))["cases"]


def brute_force_tally(
    records: list[Record],
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    tie_tolerance: float = 0.0,
) -> PairTally:
    """Count every unordered pair directly from the stated comparability rule."""

    direction = (
        score_direction
        if isinstance(score_direction, ScoreDirection)
        else ScoreDirection(score_direction)
    )
    tally = PairTally(total_pairs=len(records) * (len(records) - 1) // 2)
    participants: set[int] = set()

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            left = records[i]
            right = records[j]
            event_record: Record | None = None
            other_record: Record | None = None
            same_time = False

            if float(left.time) == float(right.time):
                same_time = True
                if left.event and not right.event:
                    event_record, other_record = left, right
                elif right.event and not left.event:
                    event_record, other_record = right, left
                elif left.event and right.event:
                    tally.simultaneous_event_event_pairs += 1
                    continue
                else:
                    tally.simultaneous_censored_censored_pairs += 1
                    continue
            elif float(left.time) < float(right.time):
                if not left.event:
                    tally.censored_earlier_pairs += 1
                    continue
                event_record, other_record = left, right
            else:
                if not right.event:
                    tally.censored_earlier_pairs += 1
                    continue
                event_record, other_record = right, left

            assert event_record is not None and other_record is not None
            tally.comparable_pairs += 1
            if same_time:
                tally.tied_time_pairs += 1

            event_risk = directional_score(event_record.score, direction)
            other_risk = directional_score(other_record.score, direction)
            if abs(event_risk - other_risk) <= tie_tolerance:
                relation = PairRelation.TIED_SCORE
                tally.tied_score_pairs += 1
            elif event_risk > other_risk:
                relation = PairRelation.CONCORDANT
                tally.concordant_pairs += 1
            else:
                relation = PairRelation.DISCORDANT
                tally.discordant_pairs += 1

            # Recover the two original indices through object identity.
            if event_record is left:
                participants.update((i, j))
            else:
                participants.update((j, i))

    tally.participating_sample_count = len(participants)
    tally.distinct_time_points = len({float(record.time) for record in records})
    tally.active_risk_time_points = tally.distinct_time_points
    if not tally.reconciled:
        raise AssertionError(f"brute reference did not reconcile: {tally.to_dict()}")
    return tally


def simultaneous_events_records() -> list[Record]:
    # One earlier event and three simultaneous later events. The three
    # same-time event-event pairs are incomparable.
    return [
        Record("sim-0", 1.0, True, 10.0),
        Record("sim-1", 2.0, True, 20.0),
        Record("sim-2", 2.0, True, 30.0),
        Record("sim-3", 2.0, True, 5.0),
    ]


def same_time_event_censor_tied_records() -> list[Record]:
    return [
        Record("tie-event", 1.0, True, 2.0),
        Record("tie-censor-equal", 1.0, False, 2.0),
        Record("tie-censor-lower", 1.0, False, 1.0),
    ]


def mixed_ties_tail_records() -> list[Record]:
    # Groups: one early event, one earlier censor, a mixed three-record time,
    # and one singleton latest event. The latest event has no counterpart as
    # an anchor but remains a valid later counterpart for earlier events.
    return [
        Record("mix-early-event", 1.0, True, 1.0),
        Record("mix-earlier-censor", 2.0, False, 0.0),
        Record("mix-mid-event-a", 3.0, True, 0.0),
        Record("mix-mid-censor", 3.0, False, 0.0),
        Record("mix-mid-event-b", 3.0, True, 1.0),
        Record("mix-tail-event", 4.0, True, 1.0),
    ]


def direction_reversed_records() -> list[Record]:
    # Raw scores increase with time. Risk direction gives 0; explicit
    # survival direction gives 1 because larger raw scores mean longer outcome.
    return [
        Record("dir-a", 1.0, True, 1.0),
        Record("dir-b", 2.0, True, 2.0),
        Record("dir-c", 3.0, True, 3.0),
    ]


def all_censored_records() -> list[Record]:
    return [
        Record("c1", 1.0, False, 1.0),
        Record("c2", 2.0, False, 2.0),
        Record("c3", 3.0, False, 3.0),
    ]
