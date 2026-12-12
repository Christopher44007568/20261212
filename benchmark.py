#!/usr/bin/env python3
"""End-to-end benchmark for the grouped interval coverage audit CLI."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
THRESHOLD_RECORDS_PER_SECOND = 1_500_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def go_version() -> str:
    result = subprocess.run(
        ["go", "version"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def generate_fixture(path: Path, record_count: int) -> None:
    with path.open("w", encoding="utf-8", buffering=1 << 20) as output:
        batch: list[str] = []
        for index in range(record_count):
            width = 1.0 + (index % 9) * 0.25
            lower = -width / 2.0
            upper = width / 2.0
            segment_id = f"tail-{index % 37}"
            model_version = "v1" if index % 3 == 0 else "v2"
            # A deterministic sparse miss stream keeps the fixture realistic.
            outcome = upper + 0.25 if index % 17 == 0 else 0.0
            record = {
                "sequence": index,
                "sample_id": f"s-{index:09d}",
                "segment_id": segment_id,
                "model_version": model_version,
                "lower": lower,
                "upper": upper,
                "outcome": outcome,
            }
            batch.append(json.dumps(record, separators=(",", ":")))
            if len(batch) == 10_000:
                output.write("\n".join(batch) + "\n")
                batch.clear()
        if batch:
            output.write("\n".join(batch) + "\n")


def run_round(binary: Path, fixture: Path, report: Path) -> float:
    started = time.perf_counter()
    completed = subprocess.run(
        [str(binary), str(fixture), "--output", str(report)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"CLI failed with code {completed.returncode}: {completed.stderr}"
        )
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1_500_000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark-report.json")
    args = parser.parse_args()

    if args.records <= 0 or args.rounds <= 0:
        parser.error("records and rounds must be positive")

    with tempfile.TemporaryDirectory(prefix="interval-coverage-bench-") as temp:
        temporary = Path(temp)
        binary = temporary / "interval-coverage-audit"
        fixture = temporary / "records.jsonl"
        report_path = temporary / "report.json"

        build_started = time.perf_counter()
        subprocess.run(
            ["go", "build", "-o", str(binary), "./cmd/interval-coverage-audit"],
            cwd=ROOT,
            check=True,
            env=os.environ.copy(),
        )
        build_seconds = time.perf_counter() - build_started

        generate_started = time.perf_counter()
        generate_fixture(fixture, args.records)
        generate_seconds = time.perf_counter() - generate_started
        fixture_bytes = fixture.stat().st_size

        round_reports = []
        for round_index in range(1, args.rounds + 1):
            elapsed = run_round(binary, fixture, report_path)
            rate = args.records / elapsed
            round_reports.append(
                {
                    "round": round_index,
                    "elapsed_seconds": round(elapsed, 6),
                    "records_per_second": round(rate, 3),
                }
            )

        audit_report = json.loads(report_path.read_text(encoding="utf-8"))

    rates = [item["records_per_second"] for item in round_reports]
    median_rate = statistics.median(rates)
    diagnostics = audit_report["diagnostics"]
    correctness = {
        "received_record_count": diagnostics["received_record_count"],
        "input_error_count": diagnostics["input_error_count"],
        "active_segment_group_count": diagnostics["active_segment_group_count"],
        "global_coverage": audit_report["global"]["coverage"],
        "audit_verdict": audit_report["audit_verdict"],
    }
    if diagnostics["received_record_count"] != args.records:
        raise RuntimeError("benchmark fixture record count mismatch")
    if diagnostics["input_error_count"] != 0:
        raise RuntimeError(f"benchmark input errors: {diagnostics['input_errors']}")

    report = {
        "schema": "grouped-interval-coverage-benchmark/1.0",
        "generated_at_utc": utc_now(),
        "implementation": "Go 1.24+ standard library; custom JSONL scanner and streaming group state",
        "measurement_scope": "end-to-end CLI wall time including file read, JSON parsing, deduplication, label joining, aggregation, and JSON report writing",
        "record_count": args.records,
        "rounds": args.rounds,
        "threshold_records_per_second": THRESHOLD_RECORDS_PER_SECOND,
        "median_records_per_second": round(median_rate, 3),
        "best_records_per_second": max(rates),
        "worst_records_per_second": min(rates),
        "threshold_passed": median_rate >= THRESHOLD_RECORDS_PER_SECOND,
        "build_seconds": round(build_seconds, 6),
        "fixture_generation_seconds": round(generate_seconds, 6),
        "fixture_bytes": fixture_bytes,
        "host": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "go": go_version(),
        },
        "correctness": correctness,
        "round_reports": round_reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "median_records_per_second": report["median_records_per_second"],
                "threshold_passed": report["threshold_passed"],
                "correctness": correctness,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["threshold_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
