#!/usr/bin/env python3
"""End-to-end throughput benchmark for the Rust attributable-audit CLI."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BINARY = ROOT / "target" / "release" / "attributable-audit"
GATE_RPS = 1_200_000


def generate_mixed_fixture(
    path: Path,
    records: int = 1_200_000,
    unique_persons: int = 20_000,
    group_count: int = 32,
) -> None:
    """Generate repeated cross-shard identities and real group categories."""
    with path.open("w", encoding="utf-8") as output:
        for index in range(records):
            person = index % unique_persons
            group = person % group_count
            exposed = (person & 1) == 0
            event = person % 11 == 0
            output.write(
                f'{{"person_id":"p{person}","group":"g{group}",'
                f'"group_version":1,"exposed":{str(exposed).lower()},'
                f'"event":{str(event).lower()},"version":1}}\n'
            )


def run_round(fixture: Path, report_path: Path) -> tuple[float, float, dict]:
    started = time.perf_counter()
    completed = subprocess.run(
        [
            str(BINARY),
            "estimate",
            "--input",
            str(fixture),
            "--output",
            str(report_path),
            "--compact",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"benchmark CLI failed: {completed.stderr}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    record_count = int(report.get("counts", {}).get("input_records", 0))
    return elapsed, record_count, report


def run_benchmark(records: int = 1_200_000, rounds: int = 5, output: Path | None = None) -> dict:
    if not BINARY.exists():
        raise FileNotFoundError(f"release binary missing: {BINARY}; run cargo build --release")

    with tempfile.TemporaryDirectory(prefix="af-benchmark-") as temporary:
        directory = Path(temporary)
        fixture = directory / "mixed-shards.jsonl"
        generate_mixed_fixture(fixture, records=records)

        warmup_path = directory / "warmup-report.json"
        warmup_started = time.perf_counter()
        run_round(fixture, warmup_path)
        warmup_elapsed = time.perf_counter() - warmup_started

        round_reports = []
        final_report: dict | None = None
        for round_index in range(rounds):
            report_path = directory / f"report-{round_index}.json"
            elapsed, record_count, report = run_round(fixture, report_path)
            rps = record_count / elapsed
            round_reports.append({
                "round": round_index + 1,
                "elapsed_seconds": round(elapsed, 6),
                "records_per_second": round(rps, 3),
                "input_records": record_count,
                "unique_persons": report["counts"]["unique_persons"],
                "duplicate_identity_count": report["counts"]["duplicate_identity_count"],
                "group_count": report["counts"]["group_count"],
            })
            final_report = report

    rates = [round_item["records_per_second"] for round_item in round_reports]
    median_rps = statistics.median(rates)
    summary = {
        "schema": "attributable-audit-benchmark/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "measurement_scope": "end-to-end CLI wall time including JSONL fast scan, "
        "identity/group version checks, deduplication, state updates, report serialization, and file write",
        "profile": "mixed_20k_duplicate_identities_and_32_groups",
        "warmup_elapsed_seconds": round(warmup_elapsed, 6),
        "record_count": records,
        "unique_persons": final_report["counts"]["unique_persons"] if final_report else None,
        "duplicate_identity_count": final_report["counts"]["duplicate_identity_count"] if final_report else None,
        "group_count": final_report["counts"]["group_count"] if final_report else None,
        "rounds": round_reports,
        "median_records_per_second": round(median_rps, 3),
        "minimum_records_per_second": round(min(rates), 3),
        "gate_records_per_second": GATE_RPS,
        "threshold_passed": median_rps >= GATE_RPS,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=1_200_000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "benchmark-report.json")
    args = parser.parse_args()
    summary = run_benchmark(args.records, args.rounds, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["threshold_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
