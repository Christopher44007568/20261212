#!/usr/bin/env python3
"""Reproducible performance and correctness gate for sample-proportion-audit."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "sample-proportion-audit"
THRESHOLD = 2_000_000

MIXED_GROUPS = ("control", "treatment", "variant_b", "unknown_9", "")
MIXED_KNOWN = "control,treatment,variant_b"
MIXED_EXPECTED = "control=1/3,treatment=1/3,variant_b=1/3"


def ensure_binary() -> None:
    if not BINARY.exists():
        subprocess.run(["make", "-C", str(ROOT), "build"], check=True)


def write_mixed_dataset(path: Path) -> dict[str, int]:
    unique_users = 1_800_000
    duplicate_records = 200_000
    with path.open("w", encoding="utf-8", buffering=1 << 20) as output:
        for user_index in range(unique_users):
            batch_index = min(11, user_index // 150_000)
            group = MIXED_GROUPS[user_index % len(MIXED_GROUPS)]
            output.write(
                f'{{"batch_id":"b{batch_index:03d}","seq":{user_index},'
                f'"user_id":"u{user_index:07d}","group":{json.dumps(group, ensure_ascii=False)}}}\n'
            )
        for duplicate_index in range(duplicate_records):
            batch_index = min(3, duplicate_index // 50_000)
            group = MIXED_GROUPS[duplicate_index % len(MIXED_GROUPS)]
            output.write(
                f'{{"batch_id":"b{batch_index:03d}","seq":{1_800_000 + duplicate_index},'
                f'"user_id":"u{duplicate_index:07d}","group":{json.dumps(group, ensure_ascii=False)}}}\n'
            )
    return {
        "record_count": unique_users + duplicate_records,
        "unique_users": unique_users,
        "duplicate_records": duplicate_records,
        "group_count": 5,
        "known_group_count": 3,
        "unknown_group_count": 2,
        "batch_count": 12,
    }


def write_unique_dataset(path: Path) -> dict[str, int]:
    record_count = 2_000_000
    with path.open("w", encoding="utf-8", buffering=1 << 20) as output:
        for user_index in range(record_count):
            group = "A" if user_index % 2 == 0 else "B"
            output.write(
                f'{{"batch_id":"b000","seq":{user_index},'
                f'"user_id":"u{user_index:07d}","group":"{group}"}}\n'
            )
    return {
        "record_count": record_count,
        "unique_users": record_count,
        "duplicate_records": 0,
        "group_count": 2,
        "known_group_count": 2,
        "unknown_group_count": 0,
        "batch_count": 1,
    }


def run_round(dataset: Path, report_path: Path, known: str, expected: str) -> dict:
    command = [
        str(BINARY), "audit-jsonl",
        "--input", str(dataset),
        "--known-groups", known,
        "--expected", expected,
        "--output", str(report_path),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise RuntimeError(f"benchmark CLI failed: {result.stderr}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["input_summary"]
    return {
        "elapsed_seconds": round(elapsed, 6),
        "records_per_second": round(summary["input_record_count"] / elapsed, 3),
        "unique_user_count": summary["unique_user_count"],
        "group_count": summary["distinct_group_count"],
        "batch_count": len(report["batches"]),
        "report": report,
    }


def benchmark_profile(name: str, dataset_writer, known: str, expected: str,
                      rounds: int, temporary: Path) -> dict:
    dataset = temporary / f"{name}.jsonl"
    expected_summary = dataset_writer(dataset)
    report_path = temporary / f"{name}-report.json"

    # Warm the page cache and code paths without counting it as a measured round.
    run_round(dataset, report_path, known, expected)

    round_reports = []
    for round_index in range(1, rounds + 1):
        result = run_round(dataset, report_path, known, expected)
        round_reports.append({
            "round": round_index,
            "elapsed_seconds": result["elapsed_seconds"],
            "records_per_second": result["records_per_second"],
            "unique_user_count": result["unique_user_count"],
            "group_count": result["group_count"],
            "batch_count": result["batch_count"],
        })

    final_report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = final_report["input_summary"]
    correctness = {
        "input_record_count": summary["input_record_count"] == expected_summary["record_count"],
        "unique_user_count": summary["unique_user_count"] == expected_summary["unique_users"],
        "duplicate_record_count": summary["duplicate_record_count"] == expected_summary["duplicate_records"],
        "distinct_group_count": summary["distinct_group_count"] == expected_summary["group_count"],
        "known_group_count": summary["known_group_count"] == expected_summary["known_group_count"],
        "unknown_group_count": summary["unknown_group_count"] == expected_summary["unknown_group_count"],
        "batch_count": len(final_report["batches"]) == expected_summary["batch_count"],
        "parse_error_count": summary["parse_error_count"] == 0,
    }
    rates = [round_report["records_per_second"] for round_report in round_reports]
    median_rate = sorted(rates)[len(rates) // 2]
    return {
        "profile": name,
        "record_count": expected_summary["record_count"],
        "unique_users": expected_summary["unique_users"],
        "rounds": rounds,
        "rates_records_per_second": rates,
        "median_records_per_second": median_rate,
        "best_records_per_second": max(rates),
        "worst_records_per_second": min(rates),
        "threshold_records_per_second": THRESHOLD,
        "threshold_passed": median_rate >= THRESHOLD,
        "correctness_checks_passed": all(correctness.values()),
        "correctness_checks": correctness,
        "round_reports": round_reports,
        "final_summary": summary,
    }


def host_info() -> dict[str, object]:
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model,
        "cwd": str(ROOT),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    args = parser.parse_args()
    ensure_binary()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sample-proportion-bench-") as temporary_name:
        temporary = Path(temporary_name)
        profiles = [
            benchmark_profile(
                "mixed_unknown_duplicates", write_mixed_dataset,
                MIXED_KNOWN, MIXED_EXPECTED, args.rounds, temporary,
            ),
            benchmark_profile(
                "all_unique_known_two_groups", write_unique_dataset,
                "A,B", "A=1/2,B=1/2", args.rounds, temporary,
            ),
        ]

    primary = profiles[0]
    report = {
        "schema": "sample-proportion-benchmark/1.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "record_count": primary["record_count"],
        "unique_users": primary["unique_users"],
        "rounds": args.rounds,
        "median_records_per_second": primary["median_records_per_second"],
        "best_records_per_second": primary["best_records_per_second"],
        "worst_records_per_second": primary["worst_records_per_second"],
        "threshold_records_per_second": THRESHOLD,
        "threshold_passed": all(profile["threshold_passed"] for profile in profiles),
        "measurement_scope": (
            "end-to-end CLI wall time including file read, custom JSON parsing, "
            "exact user identity map, group and batch state growth, first-anomaly "
            "selection, and JSON report output"
        ),
        "implementation": "C11 single-process streaming core with open-addressing hash tables",
        "host": host_info(),
        "profiles": profiles,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "output": str(output_path),
        "primary_median_records_per_second": report["median_records_per_second"],
        "threshold_passed": report["threshold_passed"],
        "correctness_passed": all(p["correctness_checks_passed"] for p in profiles),
    }, ensure_ascii=False, indent=2))
    if not report["threshold_passed"] or not all(p["correctness_checks_passed"] for p in profiles):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
