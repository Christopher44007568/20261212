#!/usr/bin/env python3
"""End-to-end acceptance and frozen-reference differential suite.

The C++ CLI is the production fast path.  This script builds it, runs the C++
unit checks, generates adversarial edge and shard fixtures, and compares the
CLI JSON against the independent 80-digit Decimal reference.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from leading_digit_audit import DEFAULT_POLICY, audit_records

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
FIXTURES = ARTIFACTS / "acceptance-fixtures"
CLI = ROOT / "build" / "leading-digit-audit"

CHECKS: list[dict[str, Any]] = []


def record_check(name: str, passed: bool, details: Any = None) -> bool:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    if not passed:
        print(f"FAIL {name}: {details}", file=sys.stderr)
    else:
        print(f"PASS {name}")
    return bool(passed)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def run_cli(path: Path, *extra_args: str) -> tuple[int, dict[str, Any] | None, str]:
    command = [str(CLI), *extra_args, str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    report = None
    if result.returncode == 0 and result.stdout.strip():
        try:
            report = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            return result.returncode, None, f"JSON decode error: {exc}\n{result.stdout[:1000]}"
    return result.returncode, report, result.stderr


def close_number(actual: Any, expected: Any, tolerance: float = 1e-10) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=1e-12)
    return actual == expected


def compare_location(actual: dict[str, Any] | None,
                    expected: dict[str, Any] | None,
                    failures: list[str], prefix: str,
                    full_source_line: bool) -> None:
    if expected is None:
        if actual is not None:
            failures.append(f"{prefix}: expected null location, got {actual}")
        return
    if actual is None:
        failures.append(f"{prefix}: expected location {expected}")
        return
    fields = ["kind", "position", "record_id", "segment_id", "digit", "reason"]
    if full_source_line:
        fields.extend(["line", "source"])
    for field in fields:
        if actual.get(field) != expected.get(field):
            failures.append(
                f"{prefix}.{field}: actual={actual.get(field)!r} "
                f"expected={expected.get(field)!r}"
            )


def compare_reports(actual: dict[str, Any], expected: dict[str, Any],
                    *, full_source_line: bool = False) -> list[str]:
    failures: list[str] = []

    for field in [
        "record_count",
        "valid_sample_count",
        "invalid_record_count",
        "segment_count",
        "retained_record_count",
    ]:
        if actual.get(field) != expected.get(field):
            failures.append(f"{field}: actual={actual.get(field)} expected={expected.get(field)}")

    actual_counts = {int(k): v for k, v in actual.get("digit_counts", {}).items()}
    expected_counts = {int(k): v for k, v in expected.get("digit_counts", {}).items()}
    for digit in range(1, 10):
        if actual_counts.get(digit) != expected_counts.get(digit):
            failures.append(
                f"digit_counts[{digit}]: actual={actual_counts.get(digit)} "
                f"expected={expected_counts.get(digit)}"
            )

    actual_segments = {segment["segment_id"]: segment for segment in actual["segments"]}
    expected_segments = {segment["segment_id"]: segment for segment in expected["segments"]}
    if set(actual_segments) != set(expected_segments):
        failures.append(
            f"segment IDs: actual={sorted(actual_segments)} "
            f"expected={sorted(expected_segments)}"
        )

    numeric_segment_fields = [
        "mad",
        "max_abs_share_deviation",
        "chi_square",
        "chi_square_p_value",
        "severity_score",
    ]
    for segment_id, expected_segment in expected_segments.items():
        actual_segment = actual_segments.get(segment_id)
        if actual_segment is None:
            continue
        for field in [
            "record_count",
            "valid_sample_count",
            "invalid_record_count",
            "sample_status",
            "suspicious",
            "max_share_deviation_digit",
            "triggered_rules",
        ]:
            if actual_segment.get(field) != expected_segment.get(field):
                failures.append(
                    f"segment {segment_id}.{field}: "
                    f"actual={actual_segment.get(field)!r} "
                    f"expected={expected_segment.get(field)!r}"
                )
        if actual_segment.get("digit_counts") != expected_segment.get("digit_counts"):
            failures.append(
                f"segment {segment_id}.digit_counts: "
                f"actual={actual_segment.get('digit_counts')} "
                f"expected={expected_segment.get('digit_counts')}"
            )
        for field in numeric_segment_fields:
            if not close_number(actual_segment.get(field), expected_segment.get(field)):
                failures.append(
                    f"segment {segment_id}.{field}: "
                    f"actual={actual_segment.get(field)} "
                    f"expected={expected_segment.get(field)}"
                )
        actual_digits = {item["digit"]: item for item in actual_segment["digits"]}
        expected_digits = {item["digit"]: item for item in expected_segment["digits"]}
        for digit, expected_digit in expected_digits.items():
            actual_digit = actual_digits[digit]
            for field in [
                "count",
                "expected_count",
                "count_deviation",
                "observed_share",
                "expected_share",
                "share_deviation",
                "absolute_share_deviation",
                "standardized_residual",
            ]:
                if not close_number(actual_digit.get(field), expected_digit.get(field)):
                    failures.append(
                        f"segment {segment_id}.digit {digit}.{field}: "
                        f"actual={actual_digit.get(field)} expected={expected_digit.get(field)}"
                    )
        compare_location(
            actual_segment.get("first_anomaly"),
            expected_segment.get("first_anomaly"),
            failures,
            f"segment {segment_id}.first_anomaly",
            full_source_line,
        )
        compare_location(
            actual_segment.get("first_invalid"),
            expected_segment.get("first_invalid"),
            failures,
            f"segment {segment_id}.first_invalid",
            full_source_line,
        )

    actual_suspicious_ids = [segment["segment_id"] for segment in actual["suspicious_segments"]]
    expected_suspicious_ids = [segment["segment_id"] for segment in expected["suspicious_segments"]]
    if actual_suspicious_ids != expected_suspicious_ids:
        failures.append(
            f"suspicious order/IDs: actual={actual_suspicious_ids} "
            f"expected={expected_suspicious_ids}"
        )

    for field in ["first_anomaly", "first_distribution_anomaly", "first_invalid"]:
        compare_location(
            actual.get(field),
            expected.get(field),
            failures,
            field,
            full_source_line,
        )

    return failures


def build_edge_fixtures() -> list[dict[str, Any]]:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []

    empty_path = FIXTURES / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    cases.append({
        "name": "empty-jsonl",
        "path": empty_path,
        "records": [],
        "full_source_line": True,
    })

    header_only = FIXTURES / "header-only.csv"
    header_only.write_text(
        "record_id,segment_id,amount\n", encoding="utf-8", newline="\n"
    )
    cases.append({
        "name": "header-only-csv",
        "path": header_only,
        "records": [],
        "format_args": ["--format", "csv"],
        "full_source_line": False,
    })

    power_values = [
        "1", "10", "100", "1000", "1e0", "1e1", "1E2",
        "0.1", "0.01", "0.001", "10.00", "100.000",
        "1.000000", "1000000000",
    ]
    power_records = [
        {"record_id": f"power-{index}", "segment_id": "power-scale",
         "amount": value}
        for index, value in enumerate(power_values)
    ]
    power_path = FIXTURES / "power-of-ten.jsonl"
    write_jsonl(power_path, power_records)
    cases.append({
        "name": "power-of-ten-scaling",
        "path": power_path,
        "records": power_records,
        "full_source_line": True,
        "assertions": lambda report: (
            report["valid_sample_count"] == len(power_values)
            and report["digit_counts"]["1"] == len(power_values)
            and report["segments"][0]["digit_counts"][0] == len(power_values)
        ),
    })

    duplicate_records = []
    for index in range(8):
        duplicate_records.append({
            "record_id": "same-record-id",
            "segment_id": "duplicates",
            "amount": "42.42",
        })
    duplicate_path = FIXTURES / "duplicates.jsonl"
    write_jsonl(duplicate_path, duplicate_records)
    cases.append({
        "name": "duplicate-records-are-counted",
        "path": duplicate_path,
        "records": duplicate_records,
        "full_source_line": True,
        "assertions": lambda report: (
            report["record_count"] == 8
            and report["valid_sample_count"] == 8
            and report["digit_counts"]["4"] == 8
            and report["segments"][0]["valid_sample_count"] == 8
        ),
    })

    extreme_records = [
        {"record_id": "huge-high", "segment_id": "extreme-magnitude",
         "amount": "9" + "0" * 5000 + ".0001"},
        {"record_id": "tiny-low", "segment_id": "extreme-magnitude",
         "amount": "0." + "0" * 5000 + "2"},
        {"record_id": "huge-exponent", "segment_id": "extreme-magnitude",
         "amount": "1e" + "9" * 5000},
        {"record_id": "double-max-like", "segment_id": "extreme-magnitude",
         "amount": "1.7976931348623157e308"},
        {"record_id": "double-min-like", "segment_id": "extreme-magnitude",
         "amount": "-1.7976931348623157e-308"},
        {"record_id": "negative-four", "segment_id": "extreme-magnitude",
         "amount": "-45.678"},
    ]
    extreme_path = FIXTURES / "extreme-magnitudes.jsonl"
    write_jsonl(extreme_path, extreme_records)
    cases.append({
        "name": "extreme-and-arbitrary-length-magnitudes",
        "path": extreme_path,
        "records": extreme_records,
        "full_source_line": True,
        "assertions": lambda report: (
            report["valid_sample_count"] == 6
            and report["digit_counts"]["9"] == 1
            and report["digit_counts"]["2"] == 1
            and report["digit_counts"]["1"] == 3
            and report["digit_counts"]["4"] == 1
        ),
    })

    invalid_records = [
        {"record_id": "zero", "segment_id": "validity", "amount": "0"},
        {"record_id": "zero-decimal", "segment_id": "validity", "amount": "0.0000"},
        {"record_id": "text", "segment_id": "validity", "amount": "not-money"},
        {"record_id": "nan", "segment_id": "validity", "amount": "NaN"},
        {"record_id": "json-null", "segment_id": "validity", "amount": None},
        {"record_id": "missing", "segment_id": "validity"},
        {"record_id": "good", "segment_id": "validity", "amount": "78.9"},
    ]
    invalid_path = FIXTURES / "invalid-and-valid.jsonl"
    write_jsonl(invalid_path, invalid_records)
    cases.append({
        "name": "invalid-numbers-have-first-position",
        "path": invalid_path,
        "records": invalid_records,
        "full_source_line": True,
        "assertions": lambda report: (
            report["valid_sample_count"] == 1
            and report["invalid_record_count"] == 6
            and report["first_invalid"] is not None
            and report["first_invalid"]["position"] == 0
            and report["first_invalid"]["record_id"] == "zero"
        ),
    })

    csv_path = FIXTURES / "segmented.csv"
    csv_rows = [
        ["record_id", "segment_id", "amount"],
        ["c1", "csv-alpha", "12.5"],
        ["c2", "csv-alpha", "120"],
        ["c3", "csv-beta", "9.8"],
        ["c4", "csv-beta", "0.0098"],
    ]
    csv_path.write_text(
        "\n".join(",".join(row) for row in csv_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_records = [
        {"record_id": row[0], "segment_id": row[1], "amount": row[2]}
        for row in csv_rows[1:]
    ]
    cases.append({
        "name": "csv-header-parsing",
        "path": csv_path,
        "records": csv_records,
        "format_args": ["--format", "csv"],
        "full_source_line": False,
        "assertions": lambda report: (
            report["valid_sample_count"] == 4
            and report["digit_counts"]["1"] == 2
            and report["digit_counts"]["9"] == 2
            and {s["segment_id"] for s in report["segments"]} == {"csv-alpha", "csv-beta"}
        ),
    })

    return cases


def build_core_segment_scenario() -> tuple[Path, list[dict[str, Any]], list[Path]]:
    """Construct two opposite segment anomalies whose total is Benford-close."""
    global_counts = [91, 53, 37, 29, 24, 20, 17, 15, 14]
    a_counts = [2, 4, 28, 5, 4, 4, 4, 5, 4]
    b_counts = [89, 49, 9, 24, 20, 16, 13, 10, 10]
    assert len(global_counts) == len(a_counts) == len(b_counts) == 9
    assert [a + b for a, b in zip(a_counts, b_counts)] == global_counts
    assert sum(global_counts) == 300
    assert sum(a_counts) == 60
    assert sum(b_counts) == 240

    a_id = "A-biased-digit-3"
    b_id = "B-offset-digit-1"
    tokens: list[tuple[str, int]] = []

    # Seven B digit-one records occupy global positions 0..6.
    tokens.extend((b_id, 1) for _ in range(7))

    # Position 7 is the first A record and is digit 3. A's digit-one records
    # are emitted later, so the earliest selected anomaly digit is 3 at 7.
    tokens.append((a_id, 3))
    for digit_index, count in enumerate(a_counts, start=1):
        remaining = count - (1 if digit_index == 3 else 0)
        tokens.extend((a_id, digit_index) for _ in range(remaining))

    for digit_index, count in enumerate(b_counts, start=1):
        remaining = count - (7 if digit_index == 1 else 0)
        tokens.extend((b_id, digit_index) for _ in range(remaining))

    assert len(tokens) == 300
    records: list[dict[str, Any]] = []
    for position, (segment_id, digit) in enumerate(tokens):
        records.append({
            "record_id": f"{segment_id}-{position:04d}",
            "segment_id": segment_id,
            "amount": f"{digit}.{position:06d}",
            "position": position,
        })

    core_path = FIXTURES / "core-aggregate-close-segments-wrong.jsonl"
    write_jsonl(core_path, records)

    shard_paths: list[Path] = []
    boundaries = [(0, 75), (75, 150), (150, 225), (225, 300)]
    for shard_index, (start, end) in enumerate(boundaries):
        path = FIXTURES / f"core-shard-{shard_index}.jsonl"
        write_jsonl(path, records[start:end])
        shard_paths.append(path)
    return core_path, records, shard_paths


def build_random_differential() -> tuple[Path, list[dict[str, Any]]]:
    rng = random.Random(20261212)
    segments = [
        "north-store", "south-store", "east-online", "west-wholesale",
        "review-segment-alpha", "review-segment-beta", "small-branch",
        "extreme-ledger",
    ]
    benford_weights = [
        3010, 1761, 1249, 969, 792, 669, 580, 512, 458
    ]
    records: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None

    for index in range(12000):
        if previous is not None and rng.random() < 0.04:
            record = dict(previous)
            record["record_id"] = f"duplicate-{index}"
            record["position"] = index
            records.append(record)
            continue

        segment = segments[index % len(segments)]
        profile = rng.random()
        if profile < 0.62:
            digit = rng.choices(range(1, 10), weights=benford_weights, k=1)[0]
        else:
            digit = rng.randrange(1, 10)

        form = rng.randrange(6)
        if form == 0:
            amount = f"{digit}" + "0" * rng.randrange(0, 9)
        elif form == 1:
            fraction = "".join(str(rng.randrange(10)) for _ in range(rng.randrange(0, 7)))
            amount = f"{digit}.{fraction}" if fraction else str(digit)
        elif form == 2:
            amount = f"{digit}.{rng.randrange(0, 10**6):06d}e{rng.randrange(-8, 9)}"
        elif form == 3:
            amount = f"0.{'0' * rng.randrange(0, 5)}{digit}{rng.randrange(0, 1000)}"
        elif form == 4:
            amount = repr(rng.uniform(1, 9_999_999))
        else:
            amount = f"{digit * 111111}"[:1] + "".join(
                str(rng.randrange(10)) for _ in range(rng.randrange(0, 12))
            )

        if rng.random() < 0.015:
            amount = rng.choice(["0", "0.000", "bad", "NaN", ""])

        record = {
            "record_id": f"random-{index:06d}",
            "segment_id": segment,
            "amount": amount,
            "position": index,
        }
        records.append(record)
        previous = record

    path = FIXTURES / "random-differential.jsonl"
    write_jsonl(path, records)
    return path, records


def compare_fixture_case(case: dict[str, Any]) -> None:
    path: Path = case["path"]
    records = case["records"]
    args = list(case.get("format_args", []))
    returncode, actual, stderr = run_cli(path, *args)
    name = case["name"]
    if not record_check(f"{name}-cli-exit", returncode == 0 and actual is not None,
                        {"returncode": returncode, "stderr": stderr[-2000:]}):
        return

    expected_records = [dict(record, source=str(path)) for record in records]
    expected = audit_records(expected_records, DEFAULT_POLICY)
    failures = compare_reports(
        actual, expected, full_source_line=bool(case.get("full_source_line", False))
    )
    record_check(f"{name}-decimal-reference-parity", not failures, failures[:20])

    assertion = case.get("assertions")
    if assertion is not None:
        try:
            passed = bool(assertion(actual))
        except Exception as exc:  # noqa: BLE001 - report fixture failure
            passed = False
            assertion_error = repr(exc)
        else:
            assertion_error = None
        record_check(f"{name}-semantic-assertions", passed, assertion_error)


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)

    unit = subprocess.run(
        ["make", "test"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    (ARTIFACTS / "cpp-unit.log").write_text(
        f"$ make test\nSTDOUT:\n{unit.stdout}\nSTDERR:\n{unit.stderr}",
        encoding="utf-8",
    )
    record_check(
        "c++-unit-tests",
        unit.returncode == 0 and "74 passed" in unit.stdout,
        {"returncode": unit.returncode, "tail": unit.stdout[-2000:] + unit.stderr[-1000:]},
    )

    build = subprocess.run(
        ["make", "all"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    (ARTIFACTS / "cpp-build.log").write_text(
        f"$ make all\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}",
        encoding="utf-8",
    )
    record_check("c++-cli-build", build.returncode == 0 and CLI.exists(),
                 {"returncode": build.returncode, "stderr": build.stderr[-2000:]})
    if build.returncode != 0:
        write_report()
        return 1

    for case in build_edge_fixtures():
        compare_fixture_case(case)

    core_path, core_records, shard_paths = build_core_segment_scenario()
    returncode, core_actual, stderr = run_cli(core_path)
    record_check("core-scenario-cli-exit", returncode == 0 and core_actual is not None,
                  {"stderr": stderr[-2000:]})
    if core_actual is not None:
        expected_core = audit_records(
            [dict(record, source=str(core_path)) for record in core_records],
            DEFAULT_POLICY,
        )
        failures = compare_reports(core_actual, expected_core, full_source_line=True)
        record_check("core-scenario-decimal-parity", not failures, failures[:30])

        suspicious_ids = [s["segment_id"] for s in core_actual["suspicious_segments"]]
        record_check(
            "core-scenario-segment-identity",
            suspicious_ids == ["A-biased-digit-3", "B-offset-digit-1"],
            {"suspicious_ids": suspicious_ids},
        )
        record_check(
            "core-scenario-overall-close",
            core_actual["overall"]["mad"] < 0.005
            and not core_actual["overall"]["suspicious"],
            {"overall_mad": core_actual["overall"]["mad"],
             "overall_rules": core_actual["overall"]["triggered_rules"]},
        )
        first = core_actual["first_anomaly"]
        record_check(
            "core-scenario-first-anomaly-position",
            first is not None
            and first["position"] == 7
            and first["segment_id"] == "A-biased-digit-3"
            and first["digit"] == 3,
            first,
        )

        # Process independent shard files in reverse argument order. Explicit
        # global positions must preserve counts, identities and first location.
        shard_command = [str(CLI), *[str(path) for path in reversed(shard_paths)]]
        shard_result = subprocess.run(shard_command, capture_output=True, text=True)
        shard_report = json.loads(shard_result.stdout) if shard_result.returncode == 0 else None
        record_check("core-shards-reversed-cli-exit",
                     shard_result.returncode == 0 and shard_report is not None,
                     shard_result.stderr[-2000:])
        if shard_report is not None:
            normalized_failures = compare_reports(
                shard_report, expected_core, full_source_line=False
            )
            # Shard files have local line numbers and source paths; those are
            # intentionally not compared in the reversed multi-file invocation.
            normalized_failures = [
                failure for failure in normalized_failures
                if ".line:" not in failure and ".source:" not in failure
            ]
            record_check("core-shards-reversed-merge-parity",
                         not normalized_failures, normalized_failures[:30])
            shard_ids = [s["segment_id"] for s in shard_report["suspicious_segments"]]
            shard_first = shard_report["first_distribution_anomaly"]
            record_check(
                "core-shards-reversed-identity-and-first",
                shard_ids == ["A-biased-digit-3", "B-offset-digit-1"]
                and shard_first is not None
                and shard_first["position"] == 7
                and shard_first["segment_id"] == "A-biased-digit-3",
                {"ids": shard_ids, "first": shard_first},
            )

    random_path, random_records = build_random_differential()
    returncode, random_actual, stderr = run_cli(random_path)
    record_check("random-differential-cli-exit",
                 returncode == 0 and random_actual is not None,
                 {"stderr": stderr[-2000:]})
    if random_actual is not None:
        expected_random = audit_records(
            [dict(record, source=str(random_path)) for record in random_records],
            DEFAULT_POLICY,
        )
        failures = compare_reports(random_actual, expected_random,
                                   full_source_line=True)
        record_check("random-12k-decimal-differential", not failures, failures[:40])
        record_check(
            "random-12k-record-count",
            random_actual["record_count"] == len(random_records) == 12000,
            {"actual": random_actual["record_count"], "expected": len(random_records)},
        )

    report = write_report()
    print(f"\nAcceptance: {report['checks_passed']}/{report['checks_total']} checks passed")
    print(f"Report: {ARTIFACTS / 'acceptance-report.json'}")
    return 0 if report["overall_pass"] else 1


def write_report() -> dict[str, Any]:
    passed = sum(1 for check in CHECKS if check["passed"])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "uid": "5-0075",
        "project": "leading-digit-audit-cpp17",
        "checks_total": len(CHECKS),
        "checks_passed": passed,
        "checks_failed": len(CHECKS) - passed,
        "overall_pass": passed == len(CHECKS),
        "checks": CHECKS,
    }
    path = ARTIFACTS / "acceptance-report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    raise SystemExit(main())
