#!/usr/bin/env python3
"""End-to-end acceptance gate for the UID 5-0064 paired binary audit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from paired_binary_audit.core import analyze_long_events, analyze_shards
from paired_binary_audit.native import native_available
from reference.high_precision_reference import brute_force_reference
from tests.frozen_cases import FROZEN_CASES

ARTIFACTS = ROOT / "artifacts"
BUILD = ROOT / "build"
NATIVE_LIB = ROOT / "paired_binary_audit" / "native" / "libpb_core.so"
CPP_BENCH = BUILD / "pb_bench"


def run_command(command: list[str], *, log_path: Path | None = None, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    process = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    output = process.stdout + (("\nSTDERR:\n" + process.stderr) if process.stderr else "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output, encoding="utf-8")
    if process.returncode != 0:
        raise RuntimeError(f"command failed ({process.returncode}): {' '.join(command)}\n{output[-4000:]}")
    return process


def build_native() -> dict[str, Any]:
    BUILD.mkdir(exist_ok=True)
    run_command([
        "g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic",
        "-fPIC", "-shared",
        str(ROOT / "paired_binary_audit" / "native" / "pb_core.cpp"),
        "-o", str(NATIVE_LIB),
    ], log_path=ARTIFACTS / "native-build.log")
    run_command([
        "g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic",
        str(ROOT / "bench" / "pb_bench.cpp"),
        str(ROOT / "paired_binary_audit" / "native" / "pb_core.cpp"),
        "-o", str(CPP_BENCH),
    ], log_path=ARTIFACTS / "cpp-bench-build.log")
    return {"native_library": str(NATIVE_LIB), "cpp_benchmark": str(CPP_BENCH)}


def run_unit_tests() -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    output = result.stdout + result.stderr
    (ARTIFACTS / "unit-tests.log").write_text(output, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"unit tests failed\n{output[-6000:]}")
    tail = "\n".join(output.splitlines()[-8:])
    return {"passed": True, "log": str(ARTIFACTS / "unit-tests.log"), "tail": tail}


def check_frozen_cases() -> dict[str, Any]:
    case_reports: dict[str, Any] = {}
    failures: list[str] = []
    native_parity = True

    for name, case in FROZEN_CASES.items():
        events = case["events"]
        expected = case["expected"]
        python_report = analyze_long_events(events, backend="python")
        oracle = brute_force_reference(events)

        checks = {}
        for key, expected_value in expected.items():
            if key == "interval":
                actual = python_report["interval"]
                ok = (actual is None) if expected_value is None else actual is not None
            elif key.startswith("interval_"):
                field = {
                    "interval_point": "point_estimate",
                    "interval_lower": "lower",
                    "interval_upper": "upper",
                }[key]
                actual = python_report["interval"][field] if python_report["interval"] else None
                ok = actual is not None and abs(float(actual) - float(expected_value)) < 1e-12
            elif key in python_report:
                actual = python_report[key]
                ok = actual == expected_value
            else:
                actual = python_report["counts"].get(key)
                ok = actual == expected_value
            checks[key] = {"expected": expected_value, "actual": actual, "passed": bool(ok)}
            if not ok:
                failures.append(f"{name}.{key}: expected {expected_value!r}, got {actual!r}")

        for key in (
            "valid_pairs", "concordant_pairs", "discordant_pairs",
            "a0_b1_increase", "a1_b0_decrease", "first_anomaly_identity", "direction",
        ):
            actual = python_report["counts"].get(key, python_report.get(key))
            if actual != oracle[key]:
                failures.append(f"{name}.oracle.{key}: report={actual!r} reference={oracle[key]!r}")

        if oracle["interval_decimal"]:
            interval = python_report["interval"]
            high_precision_fields = {"lower": "high_precision_lower", "upper": "high_precision_upper"}
            for side, field in high_precision_fields.items():
                reference_value = Decimal(oracle["interval_decimal"][side])
                actual_value = Decimal(interval[field])
                if abs(actual_value - reference_value) > Decimal("1e-60"):
                    failures.append(
                        f"{name}.interval.{side} precision mismatch: {actual_value} vs {reference_value}"
                    )
        elif python_report["interval"] is not None:
            failures.append(f"{name}: expected null interval")

        native_report = None
        if native_available():
            native_report = analyze_long_events(events, backend="native")
            for key in ("status", "direction", "valid_pairs", "concordant_pairs",
                        "discordant_pairs", "first_anomaly_identity", "counts"):
                left = native_report.get(key)
                right = python_report.get(key) if key != "counts" else python_report["counts"]
                if left != right:
                    native_parity = False
                    failures.append(f"{name}.native.{key}: native={left!r} python={right!r}")

        case_reports[name] = {
            "expected_checks": checks,
            "python_summary": {
                key: python_report[key]
                for key in (
                    "status", "valid_pairs", "concordant_pairs", "discordant_pairs",
                    "direction", "first_anomaly_identity", "interval",
                )
            },
            "reference_summary": {
                key: oracle[key]
                for key in (
                    "valid_pairs", "concordant_pairs", "discordant_pairs", "direction",
                    "first_anomaly_identity", "interval_decimal",
                )
            },
            "native_summary": (
                {
                    key: native_report[key]
                    for key in (
                        "status", "valid_pairs", "concordant_pairs", "discordant_pairs",
                        "direction", "first_anomaly_identity", "interval",
                    )
                }
                if native_report else None
            ),
        }

    # The supplied example shards must merge to the frozen shard scenario.
    shard_paths = sorted((ROOT / "examples").glob("shard-*.jsonl"))
    shards = []
    for path in shard_paths:
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        shards.append(records)
    example_report = analyze_shards(shards)
    expected_shard = FROZEN_CASES["out_of_order_shards"]["expected"]
    for key, value in expected_shard.items():
        if key.startswith("interval"):
            continue
        actual = example_report.get(key, example_report["counts"].get(key))
        if actual != value:
            failures.append(f"example_shards.{key}: expected {value!r}, got {actual!r}")

    report = {
        "schema": "frozen-reference-check/1",
        "passed": not failures,
        "native_parity": native_parity,
        "cases": case_reports,
        "example_shard_report": {
            key: example_report[key]
            for key in ("status", "valid_pairs", "concordant_pairs", "discordant_pairs",
                        "direction", "first_anomaly_identity", "interval", "counts")
        },
        "failures": failures,
    }
    (ARTIFACTS / "frozen-reference-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if failures:
        raise RuntimeError("frozen checks failed:\n" + "\n".join(failures))
    return {
        "passed": True,
        "case_count": len(case_reports),
        "native_parity": native_parity,
        "report": str(ARTIFACTS / "frozen-reference-report.json"),
    }


def run_performance_gate() -> dict[str, Any]:
    process = run_command([
        str(CPP_BENCH), "--pairs", "1000000", "--runs", "3", "--warmup", "1",
        "--gate-pairs-per-second", "1000000",
        "--output", str(ARTIFACTS / "cpp-kernel-benchmark.json"),
    ], log_path=ARTIFACTS / "cpp-kernel-benchmark.log")
    benchmark = json.loads((ARTIFACTS / "cpp-kernel-benchmark.json").read_text(encoding="utf-8"))
    if not benchmark.get("passed"):
        raise RuntimeError(f"performance gate failed: {benchmark['median_pairs_per_second']:.0f} pairs/s")
    return {
        "passed": True,
        "median_pairs_per_second": benchmark["median_pairs_per_second"],
        "gate_pairs_per_second": benchmark["gate_pairs_per_second"],
        "report": str(ARTIFACTS / "cpp-kernel-benchmark.json"),
        "stdout_tail": process.stdout.strip().splitlines()[-1],
    }


def main() -> int:
    started = time.time()
    ARTIFACTS.mkdir(exist_ok=True)
    build_info = build_native()
    unit_info = run_unit_tests()
    frozen_info = check_frozen_cases()
    performance_info = run_performance_gate()

    report = {
        "task": "uid5-0064-paired-binary-audit",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": round(time.time() - started, 3),
        "passed": True,
        "build": build_info,
        "unit_tests": unit_info,
        "frozen_reference": frozen_info,
        "performance": performance_info,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("ACCEPTANCE PASSED")
    print(f"unit tests: {unit_info['tail']}")
    print(f"frozen cases: {frozen_info['case_count']} passed; native parity={frozen_info['native_parity']}")
    print(
        f"performance: {performance_info['median_pairs_per_second']:,.0f} pairs/s "
        f"(gate {performance_info['gate_pairs_per_second']:,.0f})"
    )
    print(f"report: {ARTIFACTS / 'acceptance-report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
