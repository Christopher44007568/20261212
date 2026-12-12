"""Independent high-precision reference for the attribution audit.

This implementation deliberately uses plain Python dictionaries and Decimal
arithmetic.  It is the frozen oracle used by the contract tests and
``acceptance.py``; the Rust streaming core is checked against it.
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from typing import Any, Iterable

getcontext().prec = 80

MISSING_GROUP = "__missing_group__"

Z_VALUES = {
    0.90: Decimal("1.644853626951472227343613926704654417"),
    0.95: Decimal("1.9599639845400542355245942126741556702975476101230"),
    0.99: Decimal("2.575829303548900455337594282771873738"),
}

IDENTITY_KEYS = [
    "person_id", "individual_id", "individual", "identity", "subject_id",
    "member_id", "patient_id", "user_id", "uid", "person", "id",
]
GROUP_KEYS = [
    "group", "group_id", "stratum", "cohort", "segment", "site", "ward",
    "organization", "event_group", "event_group_id", "study_group",
]
GROUP_VERSION_KEYS = [
    "group_version", "group_revision", "group_version_id",
    "group_updated_at", "group_version_token",
]
EXPOSED_KEYS = [
    "exposed", "is_exposed", "has_exposure", "exposure", "exposure_status",
    "treated", "treatment", "arm", "is_treated", "intervention",
]
CATEGORY_KEYS = [
    "exposure_category", "exposure_class", "exposure_level",
    "exposure_name", "exposure_group", "exposure_cohort", "exposure_label",
]
EXPOSURE_VERSION_KEYS = [
    "exposure_version", "exposure_revision", "exposure_updated_at",
    "exposure_version_id",
]
EVENT_KEYS = [
    "event", "has_event", "event_occurred", "event_status", "outcome",
    "label", "y", "case", "event_indicator", "occurred",
]
EVENT_VERSION_KEYS = [
    "event_version", "outcome_version", "event_revision",
    "event_updated_at", "outcome_updated_at",
]
VERSION_KEYS = ["version", "record_version", "revision", "updated_at", "update_time", "sequence", "seq"]

TRUE_TOKENS = {
    "1", "true", "t", "yes", "y", "positive", "pos", "event", "events",
    "occurred", "success", "succeeded", "present", "case",
}
FALSE_TOKENS = {
    "0", "false", "f", "no", "n", "negative", "neg", "absent", "none",
    "no_event", "not_occurred", "control",
}
TRUE_CATEGORIES = {
    "exposed", "exposure", "treated", "treatment", "intervention", "active",
    "high", "high_exposure", "case", "cases", "yes", "1",
}
FALSE_CATEGORIES = {
    "unexposed", "not_exposed", "non_exposed", "control", "reference", "ref",
    "baseline", "placebo", "untreated", "low", "low_exposure", "none", "no", "0",
}


def normalize_key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def find_field(record: dict[str, Any], keys: Iterable[str]) -> Any:
    lowered = {normalize_key(key): value for key, value in record.items()}
    for key in keys:
        if normalize_key(key) in lowered:
            return lowered[normalize_key(key)]
    return None


def identity_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            return str(value)
        return str(int(value))
    text = str(value).strip()
    if not text:
        raise ValueError("empty identity")
    return text


def optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    return text or None


def binary_value(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, float) and value.is_integer() and int(value) in (0, 1):
        return bool(int(value))
    token = normalize_key(value)
    if token in TRUE_TOKENS:
        return True
    if token in FALSE_TOKENS:
        return False
    number = float(token)
    if number == 0.0:
        return False
    if number == 1.0:
        return True
    raise ValueError(f"invalid binary value {value!r}")


def version_key(value: Any) -> tuple[int, float, str]:
    if value is None:
        return (0, 0.0, "")
    if isinstance(value, bool):
        return (1, 1.0 if value else 0.0, "")
    if isinstance(value, (int, float)):
        return (1, float(value), "")
    text = str(value).strip()
    try:
        return (1, float(text), "")
    except ValueError:
        return (2, 0.0, text)


def parse_record(record: dict[str, Any], line: int = 0) -> dict[str, Any]:
    raw_identity = find_field(record, IDENTITY_KEYS)
    if raw_identity is None:
        raise ValueError(f"line {line}: missing identity")
    identity = identity_value(raw_identity)
    record_version = version_key(find_field(record, VERSION_KEYS))

    group = optional_string(find_field(record, GROUP_KEYS))
    group_version_value = find_field(record, GROUP_VERSION_KEYS)
    group_version = version_key(group_version_value) if group_version_value is not None else record_version

    category = optional_string(find_field(record, CATEGORY_KEYS))
    explicit_exposed = binary_value(find_field(record, EXPOSED_KEYS)) if find_field(record, EXPOSED_KEYS) is not None else None
    exposed = explicit_exposed
    if exposed is None and category is not None:
        token = normalize_key(category)
        if token in TRUE_CATEGORIES:
            exposed = True
        elif token in FALSE_CATEGORIES:
            exposed = False

    exposure_version_value = find_field(record, EXPOSURE_VERSION_KEYS)
    exposure_version = version_key(exposure_version_value) if exposure_version_value is not None else record_version

    event_field = find_field(record, EVENT_KEYS)
    event = binary_value(event_field) if event_field is not None else None
    event_version_value = find_field(record, EVENT_VERSION_KEYS)
    event_version = version_key(event_version_value) if event_version_value is not None else record_version

    return {
        "line": line,
        "identity": identity,
        "group": group,
        "group_version": group_version,
        "exposed": exposed,
        "category": category,
        "exposure_version": exposure_version,
        "event": event,
        "event_version": event_version,
    }


def apply_dimension(state: tuple[Any, tuple] | None, value: Any, version: tuple) -> str:
    if state is None:
        return "applied"
    current_value, current_version = state
    if version < current_version:
        return "stale"
    if version == current_version:
        return "replayed" if current_value == value else "conflict"
    return "applied"


def decimal_or_none(value: Decimal | None) -> float | None:
    return None if value is None else float(value)


def katz_table(a: int, c: int, n1: int, n0: int, confidence: float = 0.95) -> dict[str, Any]:
    b = n1 - a
    d = n0 - c
    n = n1 + n0

    if n == 0:
        status = "empty"
    elif n1 == 0:
        status = "zero_exposed_population"
    elif n0 == 0:
        status = "all_exposed"
    elif a == 0 and c == 0:
        status = "zero_events"
    elif a == 0:
        status = "zero_exposed_events"
    elif c == 0:
        status = "zero_unexposed_events"
    else:
        status = "estimable"

    exposed_risk = Decimal(a) / Decimal(n1) if n1 else None
    unexposed_risk = Decimal(c) / Decimal(n0) if n0 else None
    rr = None
    if exposed_risk is not None and unexposed_risk is not None and unexposed_risk > 0:
        rr = exposed_risk / unexposed_risk

    af = None
    if a > 0 and n1 > 0 and n0 > 0:
        af = Decimal(1) - Decimal(c) * Decimal(n1) / (Decimal(a) * Decimal(n0))

    total_events = a + c
    paf = None
    if total_events > 0 and n0 > 0:
        paf = Decimal(1) - Decimal(c) * Decimal(n) / (Decimal(n0) * Decimal(total_events))

    interval: dict[str, Any] = {
        "method": "katz_log_risk_ratio",
        "confidence": confidence,
        "status": "interval_not_estimable",
        "risk_ratio": decimal_or_none(rr),
        "log_risk_ratio": None,
        "standard_error": None,
        "point": decimal_or_none(af),
        "lower": None,
        "upper": None,
        "risk_ratio_lower": None,
        "risk_ratio_upper": None,
        "population_point": decimal_or_none(paf),
        "population_lower": None,
        "population_upper": None,
    }

    z = Z_VALUES.get(confidence)
    if status == "estimable" and z is not None and rr is not None:
        log_rr = rr.ln()
        variance = (
            Decimal(1) / Decimal(a)
            - Decimal(1) / Decimal(n1)
            + Decimal(1) / Decimal(c)
            - Decimal(1) / Decimal(n0)
        )
        se = variance.max(Decimal(0)).sqrt()
        margin = z * se
        log_lower = log_rr - margin
        log_upper = log_rr + margin
        rr_lower = log_lower.exp()
        rr_upper = log_upper.exp()
        lower = Decimal(1) - (-log_lower).exp()
        upper = Decimal(1) - (-log_upper).exp()
        prevalence = Decimal(n1) / Decimal(n)
        paf_lower = prevalence * (rr_lower - 1) / (1 + prevalence * (rr_lower - 1))
        paf_upper = prevalence * (rr_upper - 1) / (1 + prevalence * (rr_upper - 1))
        interval.update({
            "status": status,
            "log_risk_ratio": float(log_rr),
            "standard_error": float(se),
            "lower": float(lower),
            "upper": float(upper),
            "risk_ratio_lower": float(rr_lower),
            "risk_ratio_upper": float(rr_upper),
            "population_lower": float(paf_lower),
            "population_upper": float(paf_upper),
        })

    return {
        "status": status,
        "exposed_event_count": a,
        "exposed_non_event_count": b,
        "unexposed_event_count": c,
        "unexposed_non_event_count": d,
        "exposed_population": n1,
        "unexposed_population": n0,
        "valid_population": n,
        "exposed_risk": decimal_or_none(exposed_risk),
        "unexposed_risk": decimal_or_none(unexposed_risk),
        "risk_ratio": decimal_or_none(rr),
        "attributable_fraction": decimal_or_none(af),
        "population_attributable_fraction": decimal_or_none(paf),
        "interval": interval,
    }


def reference_report(records: Iterable[dict[str, Any]], confidence: float = 0.95) -> dict[str, Any]:
    persons: dict[str, dict[str, Any]] = {}
    input_records = 0

    for line, raw in enumerate(records, start=1):
        record = parse_record(raw, line)
        input_records += 1
        person = persons.setdefault(record["identity"], {
            "group_state": None,
            "exposure_state": None,
            "category_state": None,
            "event_state": None,
            "record_count": 0,
            "conflicts": 0,
            "stale": 0,
        })
        person["record_count"] += 1

        if record["group"] is not None:
            outcome = apply_dimension(person["group_state"], record["group"], record["group_version"])
            if outcome == "applied":
                person["group_state"] = (record["group"], record["group_version"])
            elif outcome == "stale":
                person["stale"] += 1
            elif outcome == "conflict":
                person["conflicts"] += 1

        if record["exposed"] is not None:
            outcome = apply_dimension(person["exposure_state"], record["exposed"], record["exposure_version"])
            if outcome == "applied":
                person["exposure_state"] = (record["exposed"], record["exposure_version"])
            elif outcome == "stale":
                person["stale"] += 1
            elif outcome == "conflict":
                person["conflicts"] += 1

        if record["category"] is not None:
            outcome = apply_dimension(person["category_state"], record["category"], record["exposure_version"])
            if outcome == "applied":
                person["category_state"] = (record["category"], record["exposure_version"])
            elif outcome == "stale":
                person["stale"] += 1
            elif outcome == "conflict":
                person["conflicts"] += 1

        if record["event"] is not None:
            outcome = apply_dimension(person["event_state"], record["event"], record["event_version"])
            if outcome == "applied":
                person["event_state"] = (record["event"], record["event_version"])
            elif outcome == "stale":
                person["stale"] += 1
            elif outcome == "conflict":
                person["conflicts"] += 1

    groups: dict[str, dict[str, Any]] = {}
    duplicate_identities: list[str] = []
    conflicting_identities: list[str] = []
    stale_identities: list[str] = []

    for identity, person in sorted(persons.items()):
        group = person["group_state"][0] if person["group_state"] else MISSING_GROUP
        missing = person["group_state"] is None
        acc = groups.setdefault(group, {
            "group_id": None if missing else group,
            "group_label": group,
            "missing_group": missing,
            "identity_count": 0,
            "a": 0, "c": 0, "n1": 0, "n0": 0,
            "duplicate_identity_count": 0,
        })
        acc["identity_count"] += 1
        if person["record_count"] > 1:
            duplicate_identities.append(identity)
            acc["duplicate_identity_count"] += 1
        if person["conflicts"]:
            conflicting_identities.append(identity)
        if person["stale"]:
            stale_identities.append(identity)

        exposure = person["exposure_state"][0] if person["exposure_state"] else None
        event = person["event_state"][0] if person["event_state"] else None
        if exposure is not None and event is not None:
            if exposure:
                acc["n1"] += 1
                if event:
                    acc["a"] += 1
            else:
                acc["n0"] += 1
                if event:
                    acc["c"] += 1

    group_reports = []
    totals = {"a": 0, "c": 0, "n1": 0, "n0": 0}
    for acc in sorted(groups.values(), key=lambda item: (item["missing_group"], item["group_label"])):
        table = katz_table(acc["a"], acc["c"], acc["n1"], acc["n0"], confidence)
        group_reports.append({
            "group_id": acc["group_id"],
            "group_label": acc["group_label"],
            "missing_group": acc["missing_group"],
            "identity_count": acc["identity_count"],
            "duplicate_identity_count": acc["duplicate_identity_count"],
            "table": table,
        })
        for key in totals:
            totals[key] += acc[{"a": "exposed_event_count", "c": "unexposed_event_count", "n1": "exposed_population", "n0": "unexposed_population"}[key]] if False else acc[key]

    overall = katz_table(totals["a"], totals["c"], totals["n1"], totals["n0"], confidence)
    return {
        "schema": "attributable-fraction-reference/1",
        "status": overall["status"],
        "exposed_event_count": overall["exposed_event_count"],
        "unexposed_event_count": overall["unexposed_event_count"],
        "exposed_population": overall["exposed_population"],
        "unexposed_population": overall["unexposed_population"],
        "valid_population": overall["valid_population"],
        "attributable_fraction": overall["attributable_fraction"],
        "population_attributable_fraction": overall["population_attributable_fraction"],
        "interval": overall["interval"],
        "counts": {
            "input_records": input_records,
            "unique_persons": len(persons),
            "valid_persons": overall["valid_population"],
            "duplicate_identity_count": len(duplicate_identities),
            "group_count": len(groups),
            "missing_group_count": sum(1 for group in groups.values() if group["missing_group"]),
        },
        "groups": group_reports,
        "duplicate_identities": duplicate_identities,
        "anomalies": {
            "conflicting_identities": sorted(set(conflicting_identities)),
            "stale_version_identities": sorted(set(stale_identities)),
        },
        "overall": overall,
    }
