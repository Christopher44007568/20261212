#!/usr/bin/env python3
"""Run the full correctness and performance acceptance contract."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True)


def main() -> int:
    build = run(["make", "build/stable_hac_native"])
    tests = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
    benchmark = run([sys.executable, "benchmark.py", "--strict"])
    benchmark_path = ROOT / "artifacts" / "benchmark-report.json"
    report = json.loads(benchmark_path.read_text(encoding="utf-8"))
    passed = (
        build.returncode == 0
        and tests.returncode == 0
        and benchmark.returncode == 0
        and report["summary"]["tail_edges_flushed"]
        and report["summary"]["complete_dense_merges"]
        and report["summary"]["median_unique_pairs_per_second"] >= 2_000_000
        and report["summary"]["max_storage_ratio"] < 0.35
    )
    acceptance = {
        "schema_version": "stable-hac-acceptance/1",
        "passed": passed,
        "build_exit_code": build.returncode,
        "test_exit_code": tests.returncode,
        "benchmark_exit_code": benchmark.returncode,
        "test_summary": tests.stderr.strip().splitlines()[-1]
        if tests.stderr.strip()
        else "",
        "benchmark": report["summary"],
    }
    output = ROOT / "artifacts" / "acceptance-report.json"
    output.write_text(json.dumps(acceptance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (ROOT / "artifacts" / "test-report.txt").write_text(
        build.stdout + tests.stdout + tests.stderr,
        encoding="utf-8",
    )
    print(json.dumps(acceptance, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

