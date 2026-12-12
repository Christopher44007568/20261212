#!/usr/bin/env python3
"""One-command acceptance for the addr-normalization project.

The script builds the C++20 project, runs the native unit tests and CLI
contract tests, compares the optimized parser with Go net/netip on structured
and deterministic random cases, checks the memory budget, and runs the
throughput gate.  It writes artifacts/acceptance-report.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

THROUGHPUT_GATE = 20_000_000
BENCH_COUNT = 2_000_000
DIFF_COUNT = 30_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_step(name: str, command: list[str], *, cwd: Path = ROOT) -> dict:
    started = time.perf_counter()
    print(f"\n=== {name}: {' '.join(command)} ===", flush=True)
    completed = subprocess.run(command, cwd=cwd, check=False)
    duration = time.perf_counter() - started
    result = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "duration_seconds": round(duration, 3),
    }
    if completed.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {completed.returncode}")
    return result


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    started = time.perf_counter()
    checks: dict[str, object] = {}
    status = "passed"
    error: str | None = None

    try:
        checks["build"] = run_step("build", ["make", "-j4", "all"])
        checks["cpp_unit_tests"] = run_step("cpp_unit_tests", [str(ROOT / "build" / "test_addrnorm")])
        checks["cli_contract_tests"] = run_step(
            "cli_contract_tests", [sys.executable, str(ROOT / "tests" / "test_cli_contract.py")]
        )
        checks["differential"] = run_step(
            "differential_against_go_netip",
            [
                sys.executable,
                str(ROOT / "tests" / "differential_fuzz.py"),
                "--count",
                str(DIFF_COUNT),
                "--report",
                str(REPORTS / "differential-report.json"),
            ],
        )
        differential = load_json(REPORTS / "differential-report.json")
        checks["differential_summary"] = {
            "case_count": differential["case_count"],
            "mismatch_count": differential["mismatch_count"],
            "duplicate_identity_groups": differential["duplicate_identity_groups"],
        }
        if differential["mismatch_count"] != 0:
            raise RuntimeError("differential comparison found mismatches")

        checks["memory"] = run_step(
            "memory_gate", [sys.executable, str(ROOT / "scripts" / "memory_check.py")]
        )
        memory_report = load_json(ARTIFACTS / "memory-report.json")
        if not memory_report["pass"]:
            raise RuntimeError("memory budget failed")
        checks["memory_summary"] = {
            "output_text_bytes": memory_report["output_text_bytes"],
            "temporary_upper_bound_bytes": memory_report["temporary_upper_bound_bytes"],
            "temporary_ratio_of_output": memory_report["temporary_ratio_of_output"],
            "budget_ratio": 0.20,
        }

        thread_count = min(8, os.cpu_count() or 1)
        checks["serial_diagnostic_benchmark"] = run_step(
            "serial_diagnostic_benchmark",
            [
                str(ROOT / "build" / "addrnorm-bench"),
                "--count",
                "1000000",
                "--rounds",
                "3",
                "--threads",
                "1",
                "--min-rps",
                "0",
                "--report",
                str(ARTIFACTS / "benchmark-serial.json"),
            ],
        )
        serial_report = load_json(ARTIFACTS / "benchmark-serial.json")
        checks["serial_summary"] = {
            "threads": 1,
            "count": serial_report["count"],
            "best_addresses_per_second": serial_report["best_addresses_per_second"],
            "median_addresses_per_second": serial_report["median_addresses_per_second"],
        }

        checks["throughput_gate"] = run_step(
            "throughput_gate",
            [
                str(ROOT / "build" / "addrnorm-bench"),
                "--count",
                str(BENCH_COUNT),
                "--rounds",
                "7",
                "--threads",
                str(thread_count),
                "--min-rps",
                str(THROUGHPUT_GATE),
                "--report",
                str(ARTIFACTS / "benchmark.json"),
            ],
        )
        benchmark = load_json(ARTIFACTS / "benchmark.json")
        performance_summary = {
            "threads": thread_count,
            "count": benchmark["count"],
            "gate_addresses_per_second": THROUGHPUT_GATE,
            "best_addresses_per_second": benchmark["best_addresses_per_second"],
            "median_addresses_per_second": benchmark["median_addresses_per_second"],
            "pass": benchmark["pass"],
        }
        checks["performance_summary"] = performance_summary
        if not benchmark["pass"]:
            raise RuntimeError("throughput gate failed")

    except Exception as exc:  # noqa: BLE001 - report any acceptance failure
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        print(f"\nACCEPTANCE FAILED: {error}", file=sys.stderr)

    report = {
        "schema": "addrnorm-acceptance/1.0",
        "status": status,
        "started_at": started_at,
        "finished_at": utc_now(),
        "duration_seconds": round(time.perf_counter() - started, 3),
        "requirements": {
            "throughput_gate_addresses_per_second": THROUGHPUT_GATE,
            "memory_temporary_ratio_limit": 0.20,
            "differential_oracle": "Go net/netip",
        },
        "checks": checks,
        "error": error,
    }
    report_path = ARTIFACTS / "acceptance-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    committed_report_path = REPORTS / "acceptance-report.json"
    committed_report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nacceptance report: {report_path}")
    print(f"ACCEPTANCE {status.upper()}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
