"""Deterministic frozen scenarios for UID 5-0076."""

from __future__ import annotations


def row(**kwargs):
    return kwargs


EMPTY: list[dict] = []

ZERO_EXPOSURE = [
    row(person_id="z-u1", group="A", group_version=1, exposed=False, event=True, version=1),
    row(person_id="z-u2", group="A", group_version=1, exposed=False, event=True, version=1),
    row(person_id="z-u3", group="A", group_version=1, exposed=False, event=False, version=1),
]

ZERO_EVENTS = [
    *[row(person_id=f"e-{i}", group="A", group_version=1, exposed=True, event=False, version=1) for i in range(4)],
    *[row(person_id=f"n-{i}", group="A", group_version=1, exposed=False, event=False, version=1) for i in range(4)],
]

ALL_EXPOSED = [
    row(person_id="a1", group="B", group_version=1, exposed=True, event=True, version=1),
    row(person_id="a2", group="B", group_version=1, exposed=True, event=True, version=1),
    row(person_id="a3", group="B", group_version=1, exposed=True, event=True, version=1),
    row(person_id="a4", group="B", group_version=1, exposed=True, event=False, version=1),
    row(person_id="a5", group="B", group_version=1, exposed=True, event=False, version=1),
]

MISSING_GROUP = [
    row(person_id="m1", group=None, group_version=1, exposed=True, event=True, version=1),
    row(person_id="m2", group="", group_version=1, exposed=False, event=True, version=1),
    row(person_id="m3", group="A", group_version=1, exposed=True, event=False, version=1),
    row(person_id="m4", group="A", group_version=1, exposed=False, event=False, version=1),
    row(person_id="m1", group=None, group_version=1, exposed=True, event=True, version=1),
]


def build_comprehensive() -> list[dict]:
    records: list[dict] = []

    for group in ("A", "B"):
        for index in range(10):
            records.append(row(
                person_id=f"{group}-E-{index}", group=group, group_version=1,
                exposed=True, event=index < 8, version=1,
            ))
        for index in range(10):
            records.append(row(
                person_id=f"{group}-U-{index}", group=group, group_version=1,
                exposed=False, event=index < 2, version=1,
            ))

    # Exact replay deliveries must be idempotent.
    records.append(dict(records[0]))
    records.append(dict(records[10]))

    # An older group version must not move B-E-0 back to group A.
    records.append(row(
        person_id="B-E-0", group="A", group_version=0,
        exposed=True, event=True, version=0,
    ))

    # Exposure and event records arrive as separate cross-shard patches.
    records.append(row(person_id="C-X", group="C", group_version=1, exposed=True, version=1))
    records.append(row(person_id="C-X", event=True, event_version=1, version=1))
    records.append(row(person_id="C-X", group="C", group_version=1, exposed=True, version=1))
    records.append(row(person_id="C-Y", group="C", group_version=1, exposed=False, version=1))
    records.append(row(person_id="C-Y", event=False, event_version=1, version=1))

    return records


COMPREHENSIVE = build_comprehensive()

FROZEN_CASES: dict[str, dict] = {
    "empty": {
        "records": EMPTY,
        "expected": {
            "status": "empty",
            "unique_persons": 0,
            "valid_population": 0,
            "exposed_event_count": 0,
            "unexposed_event_count": 0,
            "duplicate_identity_count": 0,
            "group_count": 0,
            "attributable_fraction": None,
            "interval_status": "interval_not_estimable",
        },
    },
    "zero_exposure": {
        "records": ZERO_EXPOSURE,
        "expected": {
            "status": "zero_exposed_population",
            "unique_persons": 3,
            "valid_population": 3,
            "exposed_population": 0,
            "unexposed_population": 3,
            "exposed_event_count": 0,
            "unexposed_event_count": 2,
            "attributable_fraction": None,
            "interval_status": "interval_not_estimable",
        },
    },
    "zero_events": {
        "records": ZERO_EVENTS,
        "expected": {
            "status": "zero_events",
            "unique_persons": 8,
            "valid_population": 8,
            "exposed_population": 4,
            "unexposed_population": 4,
            "exposed_event_count": 0,
            "unexposed_event_count": 0,
            "attributable_fraction": None,
            "interval_status": "interval_not_estimable",
        },
    },
    "all_exposed": {
        "records": ALL_EXPOSED,
        "expected": {
            "status": "all_exposed",
            "unique_persons": 5,
            "valid_population": 5,
            "exposed_population": 5,
            "unexposed_population": 0,
            "exposed_event_count": 3,
            "unexposed_event_count": 0,
            "attributable_fraction": None,
            "interval_status": "interval_not_estimable",
        },
    },
    "missing_group_and_duplicates": {
        "records": MISSING_GROUP,
        "expected": {
            "status": "estimable",
            "unique_persons": 4,
            "valid_population": 4,
            "exposed_population": 2,
            "unexposed_population": 2,
            "exposed_event_count": 1,
            "unexposed_event_count": 1,
            "duplicate_identity_count": 1,
            "duplicate_record_count": 1,
            "group_count": 2,
            "missing_group_count": 1,
            "attributable_fraction": 0.0,
            "interval_status": "estimable",
        },
    },
    "comprehensive_cross_shard": {
        "records": COMPREHENSIVE,
        "expected": {
            "status": "estimable",
            "unique_persons": 42,
            "valid_population": 42,
            "exposed_population": 21,
            "unexposed_population": 21,
            "exposed_event_count": 17,
            "unexposed_event_count": 4,
            "duplicate_identity_count": 5,
            "duplicate_record_count": 6,
            "group_count": 3,
            "missing_group_count": 0,
            "attributable_fraction": 13 / 17,
            "interval_status": "estimable",
        },
    },
}
