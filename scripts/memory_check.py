#!/usr/bin/env python3
"""Verify the temporary-memory gate for the address normalization kernel.

The benchmark process owns the input corpus and the canonical output text.
Using peak RSS minus those two byte counts gives a conservative upper bound on
all other resident memory (parser state, output capacity slack, thread stacks
and runtime).  The task requires temporary space below 20% of output text.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "build" / "addrnorm-bench"
REPORT = ROOT / "artifacts" / "memory-bench.json"
OUTPUT_REPORT = ROOT / "artifacts" / "memory-report.json"


def main() -> int:
    if not BENCH.exists():
        print("missing build/addrnorm-bench; run make first", file=sys.stderr)
        return 2
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(BENCH),
        "--count", "2000000",
        "--rounds", "1",
        "--threads", "8",
        "--min-rps", "0",
        "--report", str(REPORT),
    ]
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(run.stdout)
    if run.returncode != 0:
        return run.returncode

    data = json.loads(REPORT.read_text(encoding="utf-8"))
    output_bytes = int(data["rounds"][0]["output_bytes"])
    input_bytes = int(data["input_bytes"])
    peak_rss_bytes = int(data["peak_rss_kib"]) * 1024
    temporary_upper_bound = max(0, peak_rss_bytes - input_bytes - output_bytes)
    limit = int(0.20 * output_bytes)
    ratio = temporary_upper_bound / output_bytes if output_bytes else 0.0
    passed = temporary_upper_bound <= limit

    report = {
        "schema": "addrnorm-memory/1.0",
        "input_bytes": input_bytes,
        "output_text_bytes": output_bytes,
        "peak_rss_bytes": peak_rss_bytes,
        "temporary_upper_bound_bytes": temporary_upper_bound,
        "output_budget_20_percent_bytes": limit,
        "temporary_ratio_of_output": ratio,
        "pass": passed,
        "measurement": "peak RSS minus retained input and canonical output bytes",
    }
    OUTPUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"MEMORY RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
