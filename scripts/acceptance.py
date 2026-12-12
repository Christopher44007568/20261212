#!/usr/bin/env python3
"""Run the complete CIDR engine acceptance and performance contract."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
QPS_FLOOR = 20_000_000
MEMORY_RATIO_LIMIT = 2.0


def run(command: list[str], *, capture: bool = True, check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(command), flush=True)
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=capture,
        check=check,
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    run(["make", "all"])

    native = run([str(ROOT / "build" / "cidr-test")])
    native_match = re.search(r"All C\+\+ tests passed: (\d+) checks", native.stdout)
    native_checks = int(native_match.group(1)) if native_match else 0
    if native.returncode != 0 or native_checks == 0:
        failures.append("native C++ tests failed")
        print(native.stdout)
        print(native.stderr, file=sys.stderr)

    differential = run([sys.executable, "tests/differential.py",
                         "--report", str(REPORTS / "differential-report.json")])
    differential_report_path = REPORTS / "differential-report.json"
    differential_report = json.loads(differential_report_path.read_text(encoding="utf-8")) if differential_report_path.exists() else {}
    differential_comparisons = differential_report.get("total_checks", 0)
    if differential.returncode != 0 or not differential_report.get("ok"):
        failures.append("differential reference tests failed")

    scenarios = [
        ("mixed", 200_000, 20_000_000, 3),
        ("hosts", 200_000, 20_000_000, 1),
        ("duplicates", 200_000, 20_000_000, 1),
        ("tail", 200_000, 20_000_000, 1),
    ]
    benchmark_results: dict[str, dict] = {}
    for mode, rules, queries, repeats in scenarios:
        report_path = REPORTS / f"benchmark-{mode}.json"
        command = [
            str(ROOT / "build" / "cidr-bench"),
            "--mode", mode,
            "--rules", str(rules),
            "--queries", str(queries),
            "--repeats", str(repeats),
            "--verify",
            "--require-qps", str(QPS_FLOOR),
            "--output", str(report_path),
        ]
        result = run(command)
        if result.returncode != 0:
            failures.append(f"benchmark {mode} exited with {result.returncode}")
            print(result.stderr, file=sys.stderr)
        if not report_path.exists():
            failures.append(f"benchmark {mode} did not write report")
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        benchmark_results[mode] = report
        if not report.get("verification_ok"):
            failures.append(f"benchmark {mode} built-in reference verification failed")
        if report.get("qps_median", 0) < QPS_FLOOR:
            failures.append(
                f"benchmark {mode} median QPS {report.get('qps_median'):.0f} below {QPS_FLOOR}"
            )
        if report.get("index_to_rule_text_ratio", 0) > MEMORY_RATIO_LIMIT:
            failures.append(
                f"benchmark {mode} index/rule-text ratio {report.get('index_to_rule_text_ratio'):.3f} "
                f"above {MEMORY_RATIO_LIMIT:.2f}"
            )

    aggregate = {
        "ok": not failures,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "compiler": "g++ 13.3 with -std=c++17 -O3 -march=native",
        },
        "contract": {
            "throughput_floor_qps_single_thread_median": QPS_FLOOR,
            "index_to_rule_text_ratio_limit": MEMORY_RATIO_LIMIT,
            "comparison_oracle": "python/cidr_reference.py full scan with longest-prefix/version/sequence order",
        },
        "tests": {
            "native_checks": native_checks,
            "differential_groups": len(differential_report.get("checks", [])),
            "differential_comparisons": differential_comparisons,
        },
        "benchmarks": benchmark_results,
        "failures": failures,
    }
    write_json(REPORTS / "acceptance-report.json", aggregate)
    write_json(ARTIFACTS / "acceptance-report.json", aggregate)

    summary = {
        "ok": aggregate["ok"],
        "native_checks": native_checks,
        "differential_comparisons": differential_comparisons,
        "benchmark_median_qps": {
            mode: round(report.get("qps_median", 0)) for mode, report in benchmark_results.items()
        },
        "index_ratios": {
            mode: round(report.get("index_to_rule_text_ratio", 0.0), 4)
            for mode, report in benchmark_results.items()
        },
        "failures": failures,
    }
    print("\nACCEPTANCE SUMMARY")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report: {REPORTS / 'acceptance-report.json'}")
    return 0 if aggregate["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
