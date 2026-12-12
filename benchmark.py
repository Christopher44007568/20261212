#!/usr/bin/env python3
"""Deterministic end-to-end throughput benchmark for leading-digit-audit.

Timing covers process startup, file reads, CSV/JSONL parsing, exact lexical
leading-digit extraction, segment aggregation, anomaly evaluation and JSON
serialization to the operating-system null device.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLI = ROOT / "build" / "leading-digit-audit"
THRESHOLD = 5_000_000
SEGMENT_COUNT = 16


def ensure_binary() -> None:
    if CLI.exists():
        return
    result = subprocess.run(["make", "all"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Build failed:\n{result.stdout}\n{result.stderr}")


def generate_csv(path: Path, record_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("record_id,segment_id,amount,position\n")
        for index in range(record_count):
            digit = (index * 7) % 9 + 1
            segment = f"segment-{index % SEGMENT_COUNT:02d}"
            amount = f"{digit}.{index % 100000:05d}"
            handle.write(
                f"r{index:08d},{segment},{amount},{index}\n"
            )


def generate_jsonl(path: Path, record_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(record_count):
            digit = (index * 7) % 9 + 1
            record = {
                "record_id": f"r{index:08d}",
                "segment_id": f"segment-{index % SEGMENT_COUNT:02d}",
                "amount": f"{digit}.{index % 100000:05d}",
                "position": index,
            }
            handle.write(json.dumps(record, separators=(",", ":")))
            handle.write("\n")


def run_once(format_name: str, path: Path) -> tuple[float, int, str]:
    command = [str(CLI), "--format", format_name, str(path)]
    started = time.perf_counter()
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        raise RuntimeError(
            f"CLI failed for {format_name} {path}: {result.returncode}\n{result.stderr}"
        )
    return elapsed, result.returncode, result.stderr


def verify_output(format_name: str, path: Path, record_count: int) -> dict:
    output_path = ROOT / "artifacts" / f"benchmark-verification-{format_name}.json"
    command = [
        str(CLI), "--format", format_name, "--output", str(output_path), str(path)
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Verification CLI failed: {result.stderr}")
    report = json.loads(output_path.read_text(encoding="utf-8"))
    if report["record_count"] != record_count:
        raise AssertionError(
            f"{format_name}: record count {report['record_count']} != {record_count}"
        )
    if report["valid_sample_count"] != record_count:
        raise AssertionError(f"{format_name}: invalid records in benchmark data")
    if report["segment_count"] != SEGMENT_COUNT:
        raise AssertionError(
            f"{format_name}: segment count {report['segment_count']} != {SEGMENT_COUNT}"
        )
    if sum(report["digit_counts"].values()) != record_count:
        raise AssertionError(f"{format_name}: digit count sum mismatch")
    return {
        "record_count": report["record_count"],
        "valid_sample_count": report["valid_sample_count"],
        "segment_count": report["segment_count"],
        "digit_counts": report["digit_counts"],
        "retained_record_count": report["retained_record_count"],
        "suspicious_segment_count": len(report["suspicious_segments"]),
    }


def benchmark_profile(format_name: str, record_count: int, rounds: int,
                      data_dir: Path) -> dict:
    path = data_dir / f"leading-benchmark-{record_count}-{format_name}.{format_name}"
    generator = generate_csv if format_name == "csv" else generate_jsonl
    print(f"Generating {format_name} fixture with {record_count:,} records...")
    generator(path, record_count)
    size_bytes = path.stat().st_size

    # One warm-up pass warms the process and file cache but is not scored.
    run_once(format_name, path)

    round_reports = []
    rates = []
    for round_index in range(1, rounds + 1):
        elapsed, _, stderr = run_once(format_name, path)
        rate = record_count / elapsed
        rates.append(rate)
        round_reports.append({
            "round": round_index,
            "elapsed_seconds": round(elapsed, 6),
            "records_per_second": round(rate, 3),
            "stderr_tail": stderr[-500:],
        })
        print(
            f"  {format_name} round {round_index}/{rounds}: "
            f"{elapsed:.3f}s, {rate:,.0f} records/s"
        )

    correctness = verify_output(format_name, path, record_count)
    median_rate = sorted(rates)[len(rates) // 2]
    peak_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    profile = {
        "format": format_name,
        "record_count": record_count,
        "input_bytes": size_bytes,
        "rounds": round_reports,
        "median_records_per_second": round(median_rate, 3),
        "best_records_per_second": round(max(rates), 3),
        "worst_records_per_second": round(min(rates), 3),
        "threshold_records_per_second": THRESHOLD,
        "threshold_passed": median_rate >= THRESHOLD,
        "correctness_passed": True,
        "correctness_summary": correctness,
        "child_peak_max_rss_kib": peak_rss_kib,
        "measurement_scope": (
            "end-to-end CLI wall time including process startup, buffered file "
            "read, format parsing, exact leading-digit extraction, segment "
            "state merge-equivalent accumulation, policy evaluation and JSON "
            "report serialization"
        ),
    }
    return profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=int, default=5_000_000)
    parser.add_argument("rounds", nargs="?", type=int, default=5)
    parser.add_argument("--formats", default="csv,jsonl",
                        help="Comma-separated formats: csv,jsonl")
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "benchmark-data"))
    parser.add_argument("--report", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    args = parser.parse_args()

    if args.records <= 0 or args.rounds <= 0:
        parser.error("records and rounds must be positive")
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    for format_name in formats:
        if format_name not in {"csv", "jsonl"}:
            parser.error(f"Unsupported format {format_name}")

    ensure_binary()
    data_dir = Path(args.data_dir)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    profiles = [
        benchmark_profile(format_name, args.records, args.rounds, data_dir)
        for format_name in formats
    ]
    overall_passed = all(profile["threshold_passed"] for profile in profiles) and all(
        profile["correctness_passed"] for profile in profiles
    )
    report = {
        "schema": "leading-digit-audit-benchmark/1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "uid": "5-0075",
        "implementation": "C++17 single-process streaming scanner with fixed 9-bucket counters per segment",
        "threshold_records_per_second": THRESHOLD,
        "overall_threshold_passed": overall_passed,
        "host": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
            "cwd": str(ROOT),
        },
        "profiles": profiles,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBenchmark report: {report_path}")
    for profile in profiles:
        print(
            f"{profile['format']}: median {profile['median_records_per_second']:,.0f} "
            f"records/s, threshold pass={profile['threshold_passed']}"
        )
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
