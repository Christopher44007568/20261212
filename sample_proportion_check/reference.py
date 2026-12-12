"""Independent standard-library reference for sample-proportion checks.

The C11 CLI is the performance path.  This module fixes the same observable
semantics in pure Python and is used by the contract/differential tests.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any, Iterable

SCHEMA_VERSION = "sample-proportion-check/1.0"

USER_KEYS = ("user_id", "userId", "userID", "uid", "user", "id", "identity")
GROUP_KEYS = ("group", "group_id", "groupId", "groupID", "experiment", "bucket", "arm", "variant")
BATCH_KEYS = ("batch_id", "batchId", "batchID", "batch", "batch_name")
BATCH_SEQUENCE_KEYS = ("batch_sequence", "batchSequence", "batch_seq")
SCENARIO_SEQUENCE_KEYS = ("sequence", "batch_sequence", "batchSequence", "seq", "order")


def parse_rational(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        return Fraction(1 if value else 0)
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        return Fraction(str(value))
    text = str(value).strip()
    if text.endswith("%"):
        return Fraction(text[:-1]) / 100
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return Fraction(int(numerator.strip()), int(denominator.strip()))
    if "." in text:
        return Fraction(text)
    return Fraction(int(text))


def fixed12(value: float) -> float:
    if not math.isfinite(value):
        value = 0.0
    return float(f"{value:.12f}")


def first_string(record: dict[str, Any], keys: Iterable[str]) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str):
            return value
    return None


def first_integer(record: dict[str, Any], keys: Iterable[str]) -> tuple[int | None, bool]:
    for key in keys:
        value = record.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value, True
        if isinstance(value, float):
            return int(value), True
        if isinstance(value, str):
            try:
                return int(value.strip()), True
            except ValueError:
                try:
                    return int(float(value.strip())), True
                except ValueError:
                    pass
    return None, False


def anomaly_code_severity(code: str) -> int:
    return {"duplicate_user": 0, "conflicting_user_group": 2}.get(code, 1)


def make_anomaly(
    *,
    code: str,
    batch_id: str,
    batch_sequence: int | None,
    canonical_rank: int,
    record_index: int,
    line_number: int,
    user_id: str,
    group_id: str,
    known_identity: bool,
    occurrence: int,
    existing_group_id: str | None = None,
    existing_batch_id: str | None = None,
    existing_record_index: int | None = None,
    existing_line_number: int | None = None,
    order_key: tuple[Any, ...],
) -> dict[str, Any]:
    if code == "duplicate_user":
        message = f"用户 {user_id} 在同一组 {group_id} 重复出现，重复记录不计权"
    elif code == "conflicting_user_group":
        message = (
            f"用户 {user_id} 进入分组 {group_id}，但该用户已归属 {existing_group_id}；"
            "保留首次稳定归属，迟到记录不改写历史"
        )
    elif code == "unknown_group":
        message = f"分组 {group_id} 不在已知身份清单中，已保留为独立未知组，没有合并到现有组"
    elif code == "missing_group":
        message = "分组字段为空或缺失，已保留为独立缺失组，没有补入任何已知组"
    else:
        message = "记录缺少用户身份，未计入任何用户分组"

    anomaly = {
        "code": code,
        "severity": anomaly_code_severity(code),
        "message": message,
        "canonical_rank": canonical_rank,
        "batch_id": batch_id,
        "batch_sequence": batch_sequence,
        "record_index": record_index,
        "line_number": line_number,
        "user_id": user_id,
        "group_id": group_id,
        "raw_group": group_id,
        "known_identity": known_identity,
        "occurrence": occurrence,
        "existing_group_id": existing_group_id,
        "existing_batch_id": existing_batch_id,
        "existing_record_index": existing_record_index,
        "existing_line_number": existing_line_number,
    }
    anomaly["_order_key"] = order_key
    return anomaly


def public_anomaly(anomaly: dict[str, Any] | None) -> dict[str, Any] | None:
    if anomaly is None:
        return None
    return {key: value for key, value in anomaly.items() if not key.startswith("_")}


class Auditor:
    def __init__(self, known_groups: list[str] | None = None,
                 expected: dict[str, Any] | None = None):
        self.known_ids = list(dict.fromkeys(known_groups or []))
        self.expected = {group: parse_rational(value) for group, value in (expected or {}).items()}
        for group in self.expected:
            if group not in self.known_ids:
                self.known_ids.append(group)
        self.groups: dict[str, dict[str, Any]] = {}
        for group_id in self.known_ids:
            self.groups[group_id] = self.new_group(group_id, True)
        self.batches: dict[str, dict[str, Any]] = {}
        self.batch_order: list[str] = []
        self.users: dict[str, dict[str, Any]] = {}
        self.input_record_count = 0
        self.parsed_record_count = 0
        self.parse_error_count = 0
        self.unidentified_user_record_count = 0
        self.unique_user_count = 0
        self.duplicate_record_count = 0
        self.conflict_record_count = 0
        self.distinct_observed_group_count = 0
        self.anomaly_counts: dict[str, int] = {}
        self.global_first: dict[str, Any] | None = None
        self.first_parse_error: str | None = None

    @staticmethod
    def new_group(group_id: str, known: bool) -> dict[str, Any]:
        status = "known" if known else ("missing_group" if group_id == "" else "unknown_group")
        return {
            "group_id": group_id,
            "known_identity": known,
            "identity_status": status,
            "observed": False,
            "count": 0,
            "unknown_user_count": 0,
            "duplicate_record_count": 0,
            "conflicting_duplicate_count": 0,
            "first_anomaly": None,
        }

    def ensure_group(self, group_id: str) -> dict[str, Any]:
        if group_id not in self.groups:
            self.groups[group_id] = self.new_group(group_id, False)
        group = self.groups[group_id]
        if not group["observed"]:
            group["observed"] = True
            self.distinct_observed_group_count += 1
        return group

    def ensure_batch(self, batch_id: str, arrival_rank: int) -> dict[str, Any]:
        if batch_id not in self.batches:
            self.batches[batch_id] = {
                "batch_id": batch_id,
                "sequence": None,
                "has_sequence": False,
                "arrival_rank": arrival_rank,
                "canonical_rank": 0,
                "record_count": 0,
                "accepted_user_count": 0,
                "duplicate_record_count": 0,
                "same_group_duplicate_count": 0,
                "conflicting_duplicate_count": 0,
                "unknown_group_record_count": 0,
                "missing_group_record_count": 0,
                "missing_user_record_count": 0,
                "anomaly_count": 0,
                "status": "accepted",
                "arrival_state": "unsequenced",
                "redelivery": False,
                "first_anomaly": None,
            }
            self.batch_order.append(batch_id)
        return self.batches[batch_id]

    def count_anomaly(self, code: str) -> None:
        self.anomaly_counts[code] = self.anomaly_counts.get(code, 0) + 1

    def add_anomaly(self, batch: dict[str, Any], group: dict[str, Any],
                    anomaly: dict[str, Any]) -> None:
        code = anomaly["code"]
        self.count_anomaly(code)
        batch["anomaly_count"] += 1
        if batch["first_anomaly"] is None:
            batch["first_anomaly"] = anomaly
        if group["first_anomaly"] is None or anomaly["_order_key"] < group["first_anomaly"]["_order_key"]:
            group["first_anomaly"] = anomaly
        if self.global_first is None or anomaly["_order_key"] < self.global_first["_order_key"]:
            self.global_first = anomaly
        if code == "conflicting_user_group":
            batch["status"] = "accepted_with_conflicts"
        elif batch["status"] == "accepted":
            batch["status"] = "accepted_with_anomalies"

    def process_record(self, batch: dict[str, Any], record: dict[str, Any],
                       record_index: int, line_number: int) -> None:
        batch["record_count"] += 1
        group_id = first_string(record, GROUP_KEYS) or ""
        group = self.ensure_group(group_id)
        if group_id == "":
            batch["missing_group_record_count"] += 1
        elif not group["known_identity"]:
            batch["unknown_group_record_count"] += 1

        user_id = first_string(record, USER_KEYS)
        order_key = (
            0 if batch["has_sequence"] else 1,
            batch["sequence"] if batch["has_sequence"] else 0,
            record_index,
            batch["arrival_rank"],
            batch["batch_id"],
        )

        if not user_id:
            batch["missing_user_record_count"] += 1
            self.unidentified_user_record_count += 1
            anomaly = make_anomaly(
                code="missing_user", batch_id=batch["batch_id"],
                batch_sequence=batch["sequence"] if batch["has_sequence"] else None,
                canonical_rank=batch["canonical_rank"], record_index=record_index,
                line_number=line_number, user_id="", group_id=group_id,
                known_identity=group["known_identity"], occurrence=0, order_key=order_key)
            self.add_anomaly(batch, group, anomaly)
            return

        if user_id not in self.users:
            self.users[user_id] = {
                "group_id": group_id,
                "batch_id": batch["batch_id"],
                "record_index": record_index,
                "line_number": line_number,
                "occurrence": 1,
            }
            self.unique_user_count += 1
            group["count"] += 1
            if not group["known_identity"]:
                group["unknown_user_count"] += 1
            batch["accepted_user_count"] += 1
            if not group["known_identity"]:
                code = "missing_group" if group_id == "" else "unknown_group"
                anomaly = make_anomaly(
                    code=code, batch_id=batch["batch_id"],
                    batch_sequence=batch["sequence"] if batch["has_sequence"] else None,
                    canonical_rank=batch["canonical_rank"], record_index=record_index,
                    line_number=line_number, user_id=user_id, group_id=group_id,
                    known_identity=False, occurrence=1, order_key=order_key)
                self.add_anomaly(batch, group, anomaly)
            return

        user = self.users[user_id]
        user["occurrence"] += 1
        self.duplicate_record_count += 1
        batch["duplicate_record_count"] += 1
        group["duplicate_record_count"] += 1

        common = dict(
            batch_id=batch["batch_id"],
            batch_sequence=batch["sequence"] if batch["has_sequence"] else None,
            canonical_rank=batch["canonical_rank"], record_index=record_index,
            line_number=line_number, user_id=user_id, group_id=group_id,
            known_identity=group["known_identity"], occurrence=user["occurrence"],
            order_key=order_key,
        )
        if user["group_id"] == group_id:
            batch["same_group_duplicate_count"] += 1
            anomaly = make_anomaly(
                code="duplicate_user",
                existing_group_id=group_id,
                existing_batch_id=user["batch_id"],
                existing_record_index=user["record_index"],
                existing_line_number=user["line_number"], **common)
        else:
            batch["conflicting_duplicate_count"] += 1
            group["conflicting_duplicate_count"] += 1
            self.conflict_record_count += 1
            anomaly = make_anomaly(
                code="conflicting_user_group",
                existing_group_id=user["group_id"],
                existing_batch_id=user["batch_id"],
                existing_record_index=user["record_index"],
                existing_line_number=user["line_number"], **common)
        self.add_anomaly(batch, group, anomaly)

    def finalize_batch_order(self) -> None:
        # Arrival-state is computed in first-arrival order.
        max_sequence: int | None = None
        for batch_id in self.batch_order:
            batch = self.batches[batch_id]
            if not batch["has_sequence"]:
                batch["arrival_state"] = "unsequenced"
                continue
            if max_sequence is not None and batch["sequence"] < max_sequence:
                batch["arrival_state"] = "late_arrival"
            else:
                batch["arrival_state"] = "in_order"
                if max_sequence is None or batch["sequence"] > max_sequence:
                    max_sequence = batch["sequence"]

        ordered = sorted(
            self.batch_order,
            key=lambda batch_id: (
                0 if not self.batches[batch_id]["has_sequence"] else 1,
                self.batches[batch_id]["sequence"] if self.batches[batch_id]["has_sequence"] else 0,
                self.batches[batch_id]["arrival_rank"],
                batch_id,
            ),
        )
        for rank, batch_id in enumerate(ordered):
            self.batches[batch_id]["canonical_rank"] = rank

    def report(self) -> dict[str, Any]:
        self.finalize_batch_order()
        stored_anomalies = [self.global_first]
        stored_anomalies.extend(group["first_anomaly"] for group in self.groups.values())
        stored_anomalies.extend(batch["first_anomaly"] for batch in self.batches.values())
        for anomaly in stored_anomalies:
            if anomaly is not None:
                anomaly["canonical_rank"] = self.batches[anomaly["batch_id"]]["canonical_rank"]
        known_total = sum(self.groups[g]["count"] for g in self.known_ids)
        has_unknown_issue = (
            self.anomaly_counts.get("unknown_group", 0) +
            self.anomaly_counts.get("missing_group", 0) > 0
        )
        has_conflict = self.conflict_record_count > 0
        has_any_anomaly = self.global_first is not None
        has_expected = bool(self.expected)
        has_nonzero_deviation = False

        group_reports = []
        for group_id in sorted(self.groups):
            group = self.groups[group_id]
            total = self.unique_user_count
            proportion = fixed12(group["count"] / total) if total else 0.0
            proportion_exact = f"{group['count']}/{total}" if total else "0/0"
            known_share = fixed12(group["count"] / known_total) if known_total else 0.0
            known_share_exact = f"{group['count']}/{known_total}" if known_total else "0/0"
            item: dict[str, Any] = {
                "group_id": group_id,
                "known_identity": group["known_identity"],
                "identity_status": group["identity_status"],
                "count": group["count"],
                "proportion": proportion,
                "proportion_exact": proportion_exact,
                "known_share": known_share,
                "known_share_exact": known_share_exact,
                "expected_proportion": None,
                "expected_exact": None,
                "deviation": None,
                "deviation_exact": None,
                "deviation_percentage_points": None,
                "direction": "not_evaluated" if group["known_identity"] else "unexpected_unknown",
                "unknown_user_count": group["unknown_user_count"],
                "duplicate_record_count": group["duplicate_record_count"],
                "conflicting_duplicate_count": group["conflicting_duplicate_count"],
                "first_anomaly": public_anomaly(group["first_anomaly"]),
            }
            expected = self.expected.get(group_id)
            if expected is not None:
                actual_denominator = total if total else 1
                deviation = Fraction(group["count"], actual_denominator) - expected
                if deviation != 0:
                    has_nonzero_deviation = True
                item["expected_proportion"] = fixed12(float(expected))
                item["expected_exact"] = f"{expected.numerator}/{expected.denominator}"
                item["deviation"] = fixed12(float(deviation))
                item["deviation_exact"] = f"{deviation.numerator}/{deviation.denominator}"
                item["deviation_percentage_points"] = fixed12(float(deviation * 100))
                item["direction"] = ("under_represented" if deviation < 0 else
                                     "over_represented" if deviation > 0 else "balanced")
            group_reports.append(item)

        batch_reports = []
        for batch_id in sorted(
            self.batch_order,
            key=lambda bid: (self.batches[bid]["canonical_rank"], bid),
        ):
            batch = self.batches[batch_id]
            batch_reports.append({
                key: value for key, value in batch.items()
                if key not in ("first_anomaly", "has_sequence")
            } | {"first_anomaly": public_anomaly(batch["first_anomaly"])})

        if has_conflict:
            verdict, overall = "integrity_failure", "identity_integrity_failure"
        elif has_unknown_issue:
            verdict, overall = "anomaly_detected", "mixed_with_unknown"
        elif has_any_anomaly or has_nonzero_deviation:
            verdict = "anomaly_detected"
            if has_nonzero_deviation:
                overall = "deviation_detected"
            elif not has_expected and self.unique_user_count == 0:
                overall = "empty"
            else:
                overall = "balanced"
        elif self.input_record_count == 0 and not has_expected:
            verdict, overall = "passed", "empty"
        else:
            verdict = "passed"
            overall = "deviation_detected" if has_expected and has_nonzero_deviation else "balanced"

        status_counts = {"accepted": 0, "accepted_with_anomalies": 0,
                         "accepted_with_conflicts": 0}
        for batch in batch_reports:
            status_counts[batch["status"]] += 1

        return {
            "schema_version": SCHEMA_VERSION,
            "status": "completed",
            "verdict": verdict,
            "overall_direction": overall,
            "input_summary": {
                "input_record_count": self.input_record_count,
                "parsed_record_count": self.parsed_record_count,
                "parse_error_count": self.parse_error_count,
                "unidentified_user_record_count": self.unidentified_user_record_count,
                "unique_user_count": self.unique_user_count,
                "duplicate_record_count": self.duplicate_record_count,
                "distinct_user_conflict_count": self.conflict_record_count,
                "distinct_group_count": self.distinct_observed_group_count,
                "known_group_count": len(self.known_ids),
                "unknown_group_count": len(self.groups) - len(self.known_ids),
            },
            "known_identities": sorted(self.known_ids),
            "expected_proportions": {
                group: fixed12(float(self.expected[group]))
                for group in sorted(self.known_ids) if group in self.expected
            },
            "groups": group_reports,
            "batches": batch_reports,
            "first_anomaly": public_anomaly(self.global_first),
            "anomaly_counts": {
                code: self.anomaly_counts[code]
                for code in ("duplicate_user", "conflicting_user_group",
                             "unknown_group", "missing_group", "missing_user")
                if self.anomaly_counts.get(code, 0)
            },
            "batch_status_counts": status_counts,
            "invariants": {
                "canonical_order_is_batch_sequence_then_record_index": True,
                "duplicate_users_not_reweighted": True,
                "late_batches_do_not_rewrite_ownership": True,
                "one_user_counted_in_one_group": True,
                "unknown_groups_kept_separate": True,
            },
            "first_parse_error": self.first_parse_error,
        }


def analyze_jsonl(records: list[dict[str, Any]], known_groups: list[str] | None = None,
                  expected: dict[str, Any] | None = None) -> dict[str, Any]:
    auditor = Auditor(known_groups, expected)
    for line_number, record in enumerate(records, start=1):
        auditor.input_record_count += 1
        if not isinstance(record, dict):
            auditor.parse_error_count += 1
            if auditor.first_parse_error is None:
                auditor.first_parse_error = f"line {line_number}: invalid JSON object"
            continue
        auditor.parsed_record_count += 1
        batch_id = first_string(record, BATCH_KEYS) or "jsonl-input"
        batch = auditor.ensure_batch(batch_id, line_number - 1)
        sequence, present = first_integer(record, BATCH_SEQUENCE_KEYS)
        if present:
            batch["has_sequence"] = True
            batch["sequence"] = sequence
        auditor.process_record(batch, record, line_number - 1, line_number)
    return auditor.report()


def analyze_scenario(scenario: dict[str, Any], known_groups: list[str] | None = None,
                     expected: dict[str, Any] | None = None) -> dict[str, Any]:
    if known_groups is None:
        known_groups = list(scenario.get("known_groups", []))
    if expected is None:
        expected = dict(scenario.get("expected_proportions", {}))
    auditor = Auditor(known_groups, expected)
    plans = scenario.get("batches", [])
    for arrival_rank, plan in enumerate(plans):
        if not isinstance(plan, dict):
            continue
        batch_id = str(plan.get("batch_id") or plan.get("id") or f"batch-{arrival_rank}")
        batch = auditor.ensure_batch(batch_id, arrival_rank)
        sequence, present = first_integer(plan, SCENARIO_SEQUENCE_KEYS)
        if present:
            batch["has_sequence"] = True
            batch["sequence"] = sequence
        records = plan.get("records", [])
        auditor.input_record_count += len(records) if isinstance(records, list) else 0

    ordered_plans = sorted(
        enumerate(plans),
        key=lambda item: (
            0 if not auditor.batches[str(item[1].get("batch_id") or item[1].get("id") or
                                      f"batch-{item[0]}")]["has_sequence"] else 1,
            auditor.batches[str(item[1].get("batch_id") or item[1].get("id") or
                                f"batch-{item[0]}")]["sequence"]
            if auditor.batches[str(item[1].get("batch_id") or item[1].get("id") or
                                  f"batch-{item[0]}")]["has_sequence"] else 0,
            item[0],
        ),
    )
    for rank, (arrival_rank, plan) in enumerate(ordered_plans):
        if not isinstance(plan, dict):
            continue
        batch_id = str(plan.get("batch_id") or plan.get("id") or f"batch-{arrival_rank}")
        batch = auditor.batches[batch_id]
        batch["canonical_rank"] = rank
        records = plan.get("records", [])
        if not isinstance(records, list):
            continue
        for record_index, record in enumerate(records):
            if not isinstance(record, dict):
                auditor.parse_error_count += 1
                continue
            auditor.parsed_record_count += 1
            auditor.process_record(batch, record, record_index, record_index + 1)
    return auditor.report()


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="sample-proportion-check")
    sub = parser.add_subparsers(dest="command", required=True)
    jsonl = sub.add_parser("audit-jsonl")
    jsonl.add_argument("--input", required=True)
    jsonl.add_argument("--output")
    jsonl.add_argument("--known-groups", default="")
    jsonl.add_argument("--expected", default="")
    scenario = sub.add_parser("scenario")
    scenario.add_argument("--input", required=True)
    scenario.add_argument("--output")
    scenario.add_argument("--known-groups", default="")
    scenario.add_argument("--expected", default="")
    args = parser.parse_args(argv)

    def csv_values(text: str) -> list[str]:
        return [part.strip() for part in text.split(",") if part.strip()]

    def expected_map(text: str) -> dict[str, str]:
        result = {}
        for item in csv_values(text):
            key, value = item.split("=", 1)
            result[key.strip()] = value.strip()
        return result

    with open(args.input, "r", encoding="utf-8") as handle:
        text = handle.read()
    known = csv_values(args.known_groups)
    expected = expected_map(args.expected)
    if args.command == "audit-jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        report = analyze_jsonl(records, known, expected)
    else:
        scenario_data = json.loads(text)
        report = analyze_scenario(scenario_data, known or None, expected or None)
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
