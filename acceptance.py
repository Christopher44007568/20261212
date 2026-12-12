#!/usr/bin/env python3
"""Run the complete correctness, restoration, accuracy, and performance gates."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    build = run(["make", "all"])
    native_test = run([str(ROOT / "build" / "test_cubic_spline")])
    python_tests = run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_*.py",
            "-v",
        ]
    )
    accuracy = run([sys.executable, "accuracy_probe.py"])
    benchmark = run([sys.executable, "benchmark.py", "--strict"])
    cli = run(
        [
            sys.executable,
            "-m",
            "cubic_spline",
            "eval",
            "examples/points.json",
            "--query",
            "0.375",
        ]
    )

    accuracy_path = ARTIFACTS / "accuracy-report.json"
    benchmark_path = ARTIFACTS / "benchmark-report.json"
    accuracy_report = (
        json.loads(accuracy_path.read_text(encoding="utf-8"))
        if accuracy_path.exists()
        else {}
    )
    benchmark_report = (
        json.loads(benchmark_path.read_text(encoding="utf-8"))
        if benchmark_path.exists()
        else {}
    )
    cli_payload: dict[str, object] = {}
    if cli.returncode == 0:
        try:
            cli_payload = json.loads(cli.stdout)
        except json.JSONDecodeError:
            cli_payload = {}

    passed = (
        build.returncode == 0
        and native_test.returncode == 0
        and python_tests.returncode == 0
        and accuracy.returncode == 0
        and benchmark.returncode == 0
        and cli.returncode == 0
        and bool(accuracy_report.get("passed"))
        and bool(benchmark_report.get("passed"))
        and len(cli_payload.get("results", [])) == 7
    )
    summary = benchmark_report.get("summary", {})
    acceptance = {
        "schema_version": "cubic-spline-acceptance/1",
        "passed": passed,
        "build_exit_code": build.returncode,
        "native_test_exit_code": native_test.returncode,
        "python_test_exit_code": python_tests.returncode,
        "accuracy_exit_code": accuracy.returncode,
        "benchmark_exit_code": benchmark.returncode,
        "cli_exit_code": cli.returncode,
        "accuracy": {
            "max_value_error": accuracy_report.get("max_value_error"),
            "max_derivative_error": accuracy_report.get("max_derivative_error"),
            "max_normalized_derivative_error": accuracy_report.get(
                "max_normalized_derivative_error"
            ),
            "restore_identity_preserved": accuracy_report.get(
                "restore_identity_preserved"
            ),
            "restore_boundary_signs_preserved": accuracy_report.get(
                "restore_boundary_signs_preserved"
            ),
        },
        "performance": {
            "median_queries_per_second": summary.get(
                "median_queries_per_second"
            ),
            "minimum_queries_per_second": summary.get(
                "minimum_queries_per_second"
            ),
            "bytes_per_control_ratio": summary.get(
                "bytes_per_control_ratio"
            ),
            "peak_rss_ratio": summary.get("peak_rss_ratio"),
            "boundary_checks": summary.get("boundary_checks"),
            "dense_checks": summary.get("dense_checks"),
        },
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(acceptance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (ARTIFACTS / "test-report.txt").write_text(
        "$ make all\n"
        + build.stdout
        + build.stderr
        + "\n$ build/test_cubic_spline\n"
        + native_test.stdout
        + native_test.stderr
        + "\n$ python -m unittest\n"
        + python_tests.stdout
        + python_tests.stderr
        + "\n$ python accuracy_probe.py\n"
        + accuracy.stdout
        + accuracy.stderr
        + "\n$ python benchmark.py --strict\n"
        + benchmark.stdout
        + benchmark.stderr
        + "\n$ python -m cubic_spline eval\n"
        + cli.stdout
        + cli.stderr,
        encoding="utf-8",
    )
    print(json.dumps(acceptance, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
