#!/usr/bin/env python3
"""Run the public regression suite and strict performance acceptance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def run(command: list[str]) -> tuple[int, str]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=600,
    )
    output = completed.stdout + completed.stderr
    return completed.returncode, output


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    test_status, test_output = run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    )
    (ARTIFACTS / "test-report.txt").write_text(test_output, encoding="utf-8")
    benchmark_status, benchmark_output = run(
        [
            sys.executable,
            "benchmark.py",
            "--strict",
            "--repeats",
            "5",
            "--output",
            str(ARTIFACTS / "benchmark-report.json"),
        ]
    )
    (ARTIFACTS / "benchmark-output.txt").write_text(
        benchmark_output, encoding="utf-8"
    )
    benchmark = json.loads(
        (ARTIFACTS / "benchmark-report.json").read_text(encoding="utf-8")
    )
    checks = {
        "unit_tests": test_status == 0,
        "native_kernel": bool(benchmark["environment"]["native"]),
        "decimal_reference_within_1e_6": bool(
            benchmark["accuracy"]["within_1e_6"]
        ),
        "class_coverage_complete": bool(benchmark["coverage_complete"]),
        "missing_tail_shard_rejected": bool(
            benchmark["missing_shard"]["strict_rejected"]
        ),
        "missing_tail_invalidates_targets": not (
            benchmark["missing_shard"]["speed_target_valid"]
            or benchmark["missing_shard"]["memory_target_valid"]
        ),
        "throughput_at_least_1_4x": bool(benchmark["speedup_at_least_1_4x"]),
        "extra_below_25_percent": bool(
            benchmark["extra_below_25_percent"]
        ),
        "benchmark_passed": benchmark_status == 0 and bool(benchmark["passed"]),
    }
    report = {
        "format": "arcface-class-sharded-acceptance-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "benchmark": benchmark,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

