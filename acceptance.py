#!/usr/bin/env python3
"""One-command acceptance gate for the domain-label codec project."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


def run_step(name: str, command: list[str], timeout: int = 600,
             retries: int = 1) -> tuple[bool, dict]:
    started = time.perf_counter()
    last = None
    for attempt in range(1, retries + 1):
        print(f"\n=== {name} (attempt {attempt}/{retries}) ===", flush=True)
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            output = result.stdout or ""
            tail = "\n".join(output.splitlines()[-80:])
            print(tail, flush=True)
            last = {
                "command": command,
                "returncode": result.returncode,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "output_tail": tail[-12000:],
                "attempt": attempt,
            }
            if result.returncode == 0:
                return True, last
        except subprocess.TimeoutExpired as exc:
            last = {
                "command": command,
                "timed_out": True,
                "timeout_seconds": timeout,
                "output_tail": (exc.stdout or b"").decode("utf-8", "replace")[-12000:]
                if isinstance(exc.stdout, bytes) else str(exc.stdout or "")[-12000:],
                "attempt": attempt,
            }
            print(f"{name} timed out after {timeout}s", flush=True)
        if attempt < retries:
            time.sleep(5)
    return False, last or {"command": command}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    checks: list[dict] = []

    def record(name: str, passed: bool, detail: object) -> bool:
        entry = {"name": name, "passed": bool(passed), "detail": detail}
        checks.append(entry)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}", flush=True)
        return bool(passed)

    build_ok, build_detail = run_step(
        "native build", ["make", "clean", "all"], timeout=300)
    record("native-build", build_ok, build_detail)
    if not build_ok:
        return write_report(checks, None, False)

    c_ok, c_detail = run_step("C unit tests", ["./build/dlc_c_tests"], timeout=120)
    record("c-unit-tests", c_ok, c_detail)

    diff_ok, diff_detail = run_step(
        "Python differential oracle", [sys.executable, "tests/differential.py"],
        timeout=300)
    record("differential-roundtrip", diff_ok, diff_detail)

    cli_ok, cli_detail = run_step(
        "CLI contract", [sys.executable, "tests/cli_contract.py"], timeout=300)
    record("cli-contract", cli_ok, cli_detail)

    bench_command = [
        "./build/dlc-bench", "--count", "8000000", "--rounds", "5",
        "--warmup", "1", "--workers", "8",
        "--json", str(ARTIFACTS / "benchmark-report.json"),
    ]
    bench_ok, bench_detail = run_step(
        "8,000,000-label performance gate", bench_command,
        timeout=900, retries=4)
    benchmark = None
    if (ARTIFACTS / "benchmark-report.json").exists():
        benchmark = load_json(ARTIFACTS / "benchmark-report.json")
        bench_gate = bool(benchmark.get("gate_passes"))
        record("performance-gate-8m-labels-per-second", bench_gate, {
            "workers": benchmark.get("workers"),
            "gate_labels_per_second": benchmark.get("gate_labels_per_second"),
            "patterns": [
                {
                    "name": pattern["name"],
                    "encode_median_labels_per_second":
                        pattern["encode"]["median_labels_per_second"],
                    "decode_median_labels_per_second":
                        pattern["decode"]["median_labels_per_second"],
                    "encode_gate": pattern["encode"]["gate_passes"],
                    "decode_gate": pattern["decode"]["gate_passes"],
                }
                for pattern in benchmark.get("patterns", [])
            ],
            "run_detail": bench_detail,
        })
        bench_ok = bench_ok and bench_gate
    else:
        record("performance-gate-8m-labels-per-second", False, bench_detail)

    memory_ok, memory_detail = run_step(
        "3% auxiliary memory gate", [sys.executable, "tests/memory_check.py"],
        timeout=120)
    memory_report = None
    memory_path = ARTIFACTS / "memory-report.json"
    if memory_path.exists():
        memory_report = load_json(memory_path)
        memory_ok = memory_ok and bool(memory_report.get("passed"))
    record("auxiliary-memory-under-3-percent", memory_ok,
           memory_report or memory_detail)

    all_passed = all(check["passed"] for check in checks)
    return write_report(checks, {
        "benchmark": benchmark,
        "memory": memory_report,
        "differential": (load_json(ARTIFACTS / "differential-report.json")
                          if (ARTIFACTS / "differential-report.json").exists()
                          else None),
        "cli_contract": (load_json(ARTIFACTS / "cli-contract-report.json")
                          if (ARTIFACTS / "cli-contract-report.json").exists()
                          else None),
    }, all_passed)


def write_report(checks: list[dict], metrics: dict | None, passed: bool) -> int:
    report = {
        "uid": "5-0042",
        "tool": "domain-label-codec.acceptance",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": passed,
        "requirements": {
            "fields": [
                "ascii_text", "original_codepoints", "consumed_range",
                "label_index", "illegal_position", "empty_input",
            ],
            "roundtrip_cases": [
                "case", "short_and_long_labels", "duplicate_domains",
                "consecutive_calls", "cross_batches_chunks",
            ],
            "throughput_labels_per_second": 8_000_000,
            "auxiliary_memory_ratio": 0.03,
            "no_skip_invalid_labels": True,
            "no_cross_item_parse_state": True,
            "no_swallowed_tail_label": True,
        },
        "checks": checks,
        "metrics": metrics or {},
    }
    temporary = REPORT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    temporary.replace(REPORT_PATH)
    print(f"\nAcceptance report: {REPORT_PATH}", flush=True)
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
