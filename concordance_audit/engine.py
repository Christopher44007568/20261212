"""Exact concordance counting and canonical comparable-pair streaming.

The aggregate engine counts time-group/risk-set relationships with integer
arithmetic and score-frequency prefix queries. It never drops incomparable
pairs: the pair accounting still reconciles every unordered sample pair.
The streaming iterator is the auditable per-pair implementation and is used
for pair JSONL output and identity checksums.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Iterable, Iterator, Sequence

from .identity import identity_sort_key, pair_identity_checksum
from .model import (
    ComparablePair,
    PairRelation,
    PairTally,
    Record,
    ScoreDirection,
    TimeRelation,
    directional_score,
)


class _FenwickCounts:
    """Small 1-based Fenwick tree for compressed score frequencies."""

    def __init__(self, size: int) -> None:
        self._tree = [0] * (size + 1)

    def add(self, position: int) -> None:
        while position < len(self._tree):
            self._tree[position] += 1
            position += position & -position

    def prefix(self, end_exclusive: int) -> int:
        """Sum compressed ranks ``[0, end_exclusive)``."""

        position = end_exclusive
        total = 0
        while position > 0:
            total += self._tree[position]
            position -= position & -position
        return total


def sort_records(records: Iterable[Record]) -> list[Record]:
    return sorted(
        records,
        key=lambda record: (
            float(record.time),
            identity_sort_key(record.identity),
        ),
    )


def build_time_groups(
    records: Sequence[Record],
) -> list[tuple[float, list[Record], int]]:
    """Return contiguous equal-time groups as ``(time, records, start)``."""

    groups: list[tuple[float, list[Record], int]] = []
    index = 0
    count = len(records)
    while index < count:
        time = float(records[index].time)
        end = index + 1
        while end < count and float(records[end].time) == time:
            end += 1
        groups.append((time, list(records[index:end]), index))
        index = end
    return groups


def classify_score_relation(
    event_score: float,
    other_score: float,
    direction: ScoreDirection | str = ScoreDirection.RISK,
    tie_tolerance: float = 0.0,
) -> PairRelation:
    """Classify one pair in event-first risk orientation."""

    event_risk = directional_score(event_score, direction)
    other_risk = directional_score(other_score, direction)
    if abs(event_risk - other_risk) <= tie_tolerance:
        return PairRelation.TIED_SCORE
    return (
        PairRelation.CONCORDANT
        if event_risk > other_risk
        else PairRelation.DISCORDANT
    )


def _pair_from_records(
    event_record: Record,
    other_record: Record,
    time_relation: TimeRelation,
    direction: ScoreDirection | str,
    tie_tolerance: float,
) -> ComparablePair:
    return ComparablePair(
        event_id=event_record.identity,
        other_id=other_record.identity,
        event_time=float(event_record.time),
        other_time=float(other_record.time),
        event_score=float(event_record.score),
        other_score=float(other_record.score),
        time_relation=time_relation,
        score_relation=classify_score_relation(
            event_record.score,
            other_record.score,
            direction,
            tie_tolerance,
        ),
        score_direction=(
            direction
            if isinstance(direction, ScoreDirection)
            else ScoreDirection(direction)
        ),
    )


def iter_comparable_pairs(
    records: Iterable[Record],
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    score_tie_tolerance: float = 0.0,
) -> Iterator[ComparablePair]:
    """Yield every comparable pair exactly once in canonical order.

    An earlier-time event anchors pairs with all later records. At one time,
    an event anchors only same-time censored records. Same-time event-event
    and censored-censored pairs are never yielded.
    """

    direction = (
        score_direction
        if isinstance(score_direction, ScoreDirection)
        else ScoreDirection(score_direction)
    )
    if score_tie_tolerance < 0:
        raise ValueError("score_tie_tolerance must be non-negative")

    ordered = sort_records(records)
    groups = build_time_groups(ordered)
    is_risk_direction = direction is ScoreDirection.RISK
    tolerance = float(score_tie_tolerance)

    for group_index, (_, group_records, _) in enumerate(groups):
        events = [record for record in group_records if record.event]
        censored = [record for record in group_records if not record.event]

        for event_record in events:
            event_score = float(event_record.score)
            event_risk = event_score if is_risk_direction else -event_score

            for censor_record in censored:
                other_score = float(censor_record.score)
                other_risk = other_score if is_risk_direction else -other_score
                if abs(event_risk - other_risk) <= tolerance:
                    relation = PairRelation.TIED_SCORE
                elif event_risk > other_risk:
                    relation = PairRelation.CONCORDANT
                else:
                    relation = PairRelation.DISCORDANT
                yield ComparablePair(
                    event_id=event_record.identity,
                    other_id=censor_record.identity,
                    event_time=float(event_record.time),
                    other_time=float(censor_record.time),
                    event_score=event_score,
                    other_score=other_score,
                    time_relation=TimeRelation.SAME_TIME_EVENT_CENSORED,
                    score_relation=relation,
                    score_direction=direction,
                )

            for later_index in range(group_index + 1, len(groups)):
                for other_record in groups[later_index][1]:
                    other_score = float(other_record.score)
                    other_risk = other_score if is_risk_direction else -other_score
                    if abs(event_risk - other_risk) <= tolerance:
                        relation = PairRelation.TIED_SCORE
                    elif event_risk > other_risk:
                        relation = PairRelation.CONCORDANT
                    else:
                        relation = PairRelation.DISCORDANT
                    yield ComparablePair(
                        event_id=event_record.identity,
                        other_id=other_record.identity,
                        event_time=float(event_record.time),
                        other_time=float(other_record.time),
                        event_score=event_score,
                        other_score=other_score,
                        time_relation=TimeRelation.STRICT_LATER,
                        score_relation=relation,
                        score_direction=direction,
                    )


def count_pair_tally(
    records: Iterable[Record],
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    score_tie_tolerance: float = 0.0,
) -> PairTally:
    """Compute exact pair counts using grouped risk-set aggregation."""

    direction = (
        score_direction
        if isinstance(score_direction, ScoreDirection)
        else ScoreDirection(score_direction)
    )
    if score_tie_tolerance < 0:
        raise ValueError("score_tie_tolerance must be non-negative")

    ordered = sort_records(records)
    sample_count = len(ordered)
    groups = build_time_groups(ordered)
    group_count = len(groups)

    tally = PairTally(total_pairs=sample_count * (sample_count - 1) // 2)
    tally.distinct_time_points = group_count
    tally.active_risk_time_points = group_count

    participant_flags = bytearray(sample_count)
    later_count_by_group = [0] * group_count
    for index, (_, group_records, start) in enumerate(groups):
        later_count_by_group[index] = sample_count - (start + len(group_records))

    # Time-only accounting and participant identity coverage.
    earlier_total = 0
    earlier_censored = 0
    earlier_events = 0

    for group_index, (_, group_records, start) in enumerate(groups):
        event_count = sum(1 for record in group_records if record.event)
        censor_count = len(group_records) - event_count

        tally.simultaneous_event_event_pairs += (
            event_count * (event_count - 1) // 2
        )
        tally.simultaneous_censored_censored_pairs += (
            censor_count * (censor_count - 1) // 2
        )
        tally.censored_earlier_pairs += earlier_censored * len(group_records)
        tally.tied_time_pairs += event_count * censor_count

        if earlier_events > 0:
            participant_flags[start : start + len(group_records)] = (
                b"\x01" * len(group_records)
            )

        has_comparable_counterpart = (
            later_count_by_group[group_index] > 0 or censor_count > 0
        )
        for local_index, record in enumerate(group_records):
            position = start + local_index
            if record.event and event_count > 0 and has_comparable_counterpart:
                participant_flags[position] = 1
            if not record.event and event_count > 0:
                participant_flags[position] = 1

        earlier_total += len(group_records)
        earlier_censored += censor_count
        earlier_events += event_count

    tally.participating_sample_count = sum(participant_flags)

    # Score classification. Groups are processed from latest to earliest so
    # the Fenwick state contains exactly the strictly later risk records.
    score_values = sorted(
        {directional_score(record.score, direction) for record in ordered}
    )
    score_rank = {value: index + 1 for index, value in enumerate(score_values)}
    later_score_tree = _FenwickCounts(len(score_values))
    later_record_count = 0
    tolerance = float(score_tie_tolerance)

    for group_index in range(group_count - 1, -1, -1):
        _, group_records, _ = groups[group_index]
        events = [record for record in group_records if record.event]
        censored = [record for record in group_records if not record.event]
        censor_count = len(censored)

        local_score_counts = Counter(
            directional_score(record.score, direction) for record in censored
        )
        local_values = sorted(local_score_counts)
        local_prefix = [0]
        for value in local_values:
            local_prefix.append(local_prefix[-1] + local_score_counts[value])

        for event_record in events:
            event_risk = directional_score(event_record.score, direction)

            lower_bound = bisect_left(score_values, event_risk - tolerance)
            upper_bound = bisect_right(score_values, event_risk + tolerance)
            later_concordant = later_score_tree.prefix(lower_bound)
            later_tied = (
                later_score_tree.prefix(upper_bound)
                - later_score_tree.prefix(lower_bound)
            )
            later_discordant = (
                later_record_count - later_score_tree.prefix(upper_bound)
            )

            tally.concordant_pairs += later_concordant
            tally.tied_score_pairs += later_tied
            tally.discordant_pairs += later_discordant

            local_lower = bisect_left(local_values, event_risk - tolerance)
            local_upper = bisect_right(local_values, event_risk + tolerance)
            tally.concordant_pairs += local_prefix[local_lower]
            tally.tied_score_pairs += (
                local_prefix[local_upper] - local_prefix[local_lower]
            )
            tally.discordant_pairs += censor_count - local_prefix[local_upper]

        for record in group_records:
            risk_score = directional_score(record.score, direction)
            later_score_tree.add(score_rank[risk_score])
        later_record_count += len(group_records)

    tally.comparable_pairs = (
        tally.concordant_pairs
        + tally.discordant_pairs
        + tally.tied_score_pairs
    )

    if not tally.reconciled:
        raise RuntimeError(
            "Concordance pair accounting failed to reconcile: "
            f"{tally.to_dict()}"
        )

    return tally


def tally_pairs(
    records: Iterable[Record],
    score_direction: ScoreDirection | str = ScoreDirection.RISK,
    score_tie_tolerance: float = 0.0,
    compute_checksum: bool = False,
) -> tuple[PairTally, Iterator[ComparablePair], int | None]:
    """Return tally, a canonical pair iterator and optional identity checksum.

    The checksum is computed while traversing the pair iterator only when
    requested. The second return value remains lazy for callers that need
    pair records.
    """

    tally = count_pair_tally(
        records,
        score_direction=score_direction,
        score_tie_tolerance=score_tie_tolerance,
    )
    pairs = iter_comparable_pairs(
        records,
        score_direction=score_direction,
        score_tie_tolerance=score_tie_tolerance,
    )
    checksum = pair_identity_checksum(pairs) if compute_checksum else None
    return tally, pairs, checksum
