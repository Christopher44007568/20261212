#!/usr/bin/env python3
"""End-to-end acceptance and performance gate for cross-lag audit."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
ARTIFACTS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from cross_lag_audit import (  # noqa: E402
    LagScanSession,
    reference_lag_scan,
    select_reference_best,
    scan_lags,
)
from cross_lag_audit.benchmark import GATE_ALIGNED_PAIRS_PER_SECOND, run_benchmark  # noqa: E402


def run_unit_tests() -> tuple[bool, str]:
    process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=240,
    )
    log = process.stdout + "\n" + process.stderr
    (ARTIFACTS / "unittest.log").write_text(log, encoding="utf-8")
    return process.returncode == 0, log


def _close(actual: float | None, expected: float | None, tolerance: float = 2e-9) -> bool:
    if expected is None:
        return actual is None
    return actual is not None and math.isfinite(actual) and abs(actual - expected) <= tolerance


def run_correctness_matrix() -> dict:
    rng = random.Random(500710071)
    cases = []
    for case_index in range(120):
        kind = case_index % 5
        nx = rng.randint(0, 80)
        ny = rng.randint(0, 80)
        lag_min = rng.randint(-12, -1)
        lag_max = rng.randint(0, 14)

        if kind == 0:
            left = [rng.uniform(-50, 50) for _ in range(nx)]
            right = [rng.uniform(-50, 50) for _ in range(ny)]
            options = {"alignment": "index"}
        elif kind == 1:
            left = {"times": list(range(nx)), "values": [rng.uniform(-10, 10) for _ in range(nx)]}
            right = {"times": [3 * j for j in range(ny)], "values": [rng.uniform(-10, 10) for _ in range(ny)]}
            options = {"alignment": "time", "tick_seconds": 1}
        elif kind == 2:
            left = {
                "times": [round(0.1 * i, 1) for i in range(nx)],
                "values": [rng.choice([-1e12, -1.0, 0.0, 1.0, 1e12, rng.uniform(-5, 5)]) for _ in range(nx)],
            }
            right = {
                "times": [round(0.5 * j, 1) for j in range(ny)],
                "values": [rng.choice([-1e12, -1.0, 0.0, 1.0, 1e12, rng.uniform(-5, 5)]) for _ in range(ny)],
            }
            options = {"alignment": "time", "tick_seconds": "0.1"}
        elif kind == 3:
            left = {"times": [rng.choice([0, 0, 1, 2]) for _ in range(nx)], "values": [rng.uniform(-4, 4) for _ in range(nx)]}
            right = {"times": [rng.choice([0, 1, 1, 2]) for _ in range(ny)], "values": [rng.uniform(-4, 4) for _ in range(ny)]}
            options = {"alignment": "time", "tick_seconds": 1, "duplicate_policy": "cartesian"}
        else:
            base_x = [rng.gauss(0, 1) for _ in range(max(nx, 1))]
            left = base_x[:nx]
            right = [base_x[(i + 5) % max(1, nx)] + rng.gauss(0, 0.02) for i in range(ny)]
            options = {"alignment": "index"}

        common = {"lag_min": lag_min, "lag_max": lag_max, **options}
        native = scan_lags(left, right, backend="native", **common)
        python = scan_lags(left, right, backend="python", **common)
        reference = reference_lag_scan(left, right, **common)

        assert len(native.lags) == len(reference)
        for native_item, python_item, ref in zip(native.lags, python.lags, reference):
            assert native_item.effective_overlap_count == ref.overlap_count, (case_index, ref.lag)
            assert python_item.effective_overlap_count == ref.overlap_count
            assert native_item.state == ref.state
            assert _close(native_item.coefficient, ref.coefficient_float), (case_index, ref.lag)
            assert _close(python_item.coefficient, ref.coefficient_float, 1e-12)
            assert native_item.sample_range["left"]["index_start"] == ref.x_index_min
            assert native_item.sample_range["right"]["index_end"] == ref.y_index_max

        expected_best = select_reference_best(reference)
        if expected_best is None:
            assert native.best_lag is None
            assert python.best_lag is None
        else:
            assert native.best_lag == expected_best.lag, (case_index, native.best_lag, expected_best.lag)
            assert python.best_lag == expected_best.lag, (case_index, python.best_lag, expected_best.lag)

        cases.append({"case": case_index, "kind": kind, "left_n": nx, "right_n": ny, "passed": True})

    edge_results = run_edge_cases()
    shard_result = run_shard_acceptance()
    return {
        "random_reference_cases": len(cases),
        "backend_parity": ["cpp17-long-double-welford", "python-welford", "decimal80-fraction-reference"],
        "cases": cases,
        "edge_cases": edge_results,
        "shard_merge": shard_result,
        "passed": True,
    }


def run_edge_cases() -> list[dict]:
    results = []
    empty = scan_lags([], [], lag_min=-2, lag_max=2)
    assert empty.status == "empty_input"
    assert len(empty.lags) == 5
    assert all(item.effective_overlap_count == 0 and item.coefficient is None for item in empty.lags)
    json.dumps(empty.to_dict(), allow_nan=False)
    results.append({"label": "empty", "status": empty.status, "lag_count": len(empty.lags), "passed": True})

    single = scan_lags([1.0], [2.0], max_lag=1)
    assert single.get(0).state == "single_overlap"
    assert single.best_lag is None
    results.append({"label": "single_point", "status": single.status, "passed": True})

    constant = scan_lags([2.0, 2.0, 2.0], [1.0, 2.0, 3.0], max_lag=1)
    assert all(item.coefficient is None for item in constant.lags)
    assert constant.best_lag is None
    results.append({"label": "constant_column", "status": constant.status, "passed": True})

    duplicate = scan_lags(
        {"times": [0, 0, 1], "values": [1.0, 2.0, 3.0]},
        {"times": [0, 0, 1], "values": [10.0, 20.0, 30.0]},
        max_lag=0,
        duplicate_policy="cartesian",
    )
    assert duplicate.get(0).effective_overlap_count == 5
    assert math.isclose(duplicate.get(0).coefficient, 9 / 14, rel_tol=1e-12)
    results.append({"label": "duplicate_time_points", "effective_overlap_count": 5, "passed": True})

    lengths = scan_lags([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0], lag_min=-10, lag_max=10)
    for item in lengths.lags:
        lower = max(0, -item.lag)
        upper = min(5, 3 - item.lag)
        expected_n = max(0, upper - lower)
        assert item.effective_overlap_count == expected_n
    assert lengths.get(10).effective_overlap_count == 0
    results.append({"label": "different_lengths_long_lag_bounds", "passed": True})

    scaled = scan_lags(
        [value * 1e12 for value in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
        [value * -1e9 for value in [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]],
        max_lag=2,
    )
    normal = scan_lags([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0], max_lag=2)
    assert scaled.best_lag == normal.best_lag
    results.append({"label": "uniform_scale_invariance", "best_lag": scaled.best_lag, "passed": True})
    return results


def run_shard_acceptance() -> dict:
    rng = random.Random(99171)
    left_times = list(range(160))
    left_values = [rng.gauss(0, 1) for _ in left_times]
    right_times = [5 * i for i in range(32)]
    right_values = [left_values[max(0, t - 15)] + rng.gauss(0, 0.01) for t in right_times]
    options = {"lag_min": -25, "lag_max": 25, "tick_seconds": 1, "backend": "native"}
    whole = scan_lags(
        {"times": left_times, "values": left_values},
        {"times": right_times, "values": right_values},
        **options,
    ).to_dict()

    left_bounds = [0, 41, 93, 160]
    right_bounds = [0, 9, 21, 32]
    session = LagScanSession(**options)
    shard_order = [2, 0, 1]
    # Four logical shards; the last left/right chunk is represented by index 2.
    for shard_index in shard_order:
        left_slice = slice(left_bounds[shard_index], left_bounds[shard_index + 1])
        right_slice = slice(right_bounds[shard_index], right_bounds[shard_index + 1])
        session.add_shard(
            {"times": left_times[left_slice], "values": left_values[left_slice]},
            {"times": right_times[right_slice], "values": right_values[right_slice]},
            shard_id=str(shard_index * 100),
        )
    merged = session.finish().to_dict()
    assert merged["lags"] == whole["lags"]
    assert merged["best_lag"] == whole["best_lag"]
    return {
        "shard_count": len(shard_order),
        "submission_order": shard_order,
        "exact_report_parity": True,
        "best_lag": merged["best_lag"],
    }


def run_cli_checks() -> dict:
    with tempfile.TemporaryDirectory(prefix="lag-acceptance-") as temporary:
        temp = Path(temporary)
        job_path = temp / "job.json"
        output_path = temp / "report.json"
        job = {
            "left": [0, 1, 4, 9, 16],
            "right": [0, 0, 0, 1, 4],
            "lag_min": -1,
            "lag_max": 3,
            "backend": "python",
        }
        job_path.write_text(json.dumps(job), encoding="utf-8")
        process = subprocess.run(
            [sys.executable, "-m", "cross_lag_audit", "scan", "--job", str(job_path), "--output", str(output_path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert process.returncode == 0, process.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["best_lag"] == 2

        empty_process = subprocess.run(
            [sys.executable, "-m", "cross_lag_audit", "scan", "--max-lag", "0", "--backend", "python"],
            cwd=ROOT,
            input=json.dumps({"left": [], "right": []}),
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert empty_process.returncode == 0, empty_process.stderr
        empty_report = json.loads(empty_process.stdout)
        assert empty_report["status"] == "empty_input"
    return {"job_cli": True, "empty_stdin_cli": True, "best_lag": report["best_lag"]}


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    unit_passed, unit_log = run_unit_tests()
    correctness = run_correctness_matrix()
    cli = run_cli_checks()
    benchmark = run_benchmark(planned_pairs=4_000_000, rounds=5)

    (ARTIFACTS / "benchmark-report.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ARTIFACTS / "benchmark-report.json", REPORTS / "benchmark-report.json")

    passed = bool(unit_passed and correctness["passed"] and all(cli.values()) and benchmark["passed"])
    report = {
        "task": "uid5-0071-cross-correlation-lag-scan",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "root": str(ROOT),
        "unit_tests_passed": unit_passed,
        "unit_test_log_tail": "\n".join(unit_log.splitlines()[-25:]),
        "correctness": correctness,
        "cli": cli,
        "performance": {
            "gate_aligned_pairs_per_second": GATE_ALIGNED_PAIRS_PER_SECOND,
            "median_throughput": benchmark["median_throughput_aligned_pairs_per_second"],
            "minimum_throughput": benchmark["minimum_throughput_aligned_pairs_per_second"],
            "passed": benchmark["passed"],
            "rounds_detail": benchmark["rounds_detail"],
            "workload": benchmark["workload"],
        },
        "passed": passed,
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ARTIFACTS / "acceptance-report.json", REPORTS / "acceptance-report.json")
    print(json.dumps({"passed": passed, "unit_tests_passed": unit_passed,
                      "median_rps": benchmark["median_throughput_aligned_pairs_per_second"],
                      "report": str(REPORTS / "acceptance-report.json")}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
