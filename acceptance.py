#!/usr/bin/env python3
"""One-command acceptance for the monotonic calibration package."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from monotonic_calibration.benchmark import run_benchmark  # noqa: E402
from monotonic_calibration.pava import fit_monotonic  # noqa: E402
from monotonic_calibration.session import MonotonicCalibrationSession  # noqa: E402


ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def exact_reference(x: list[float], y: list[float], w: list[float] | None):
    weights = [Fraction(1.0) if value is None else Fraction(value) for value in (w or [1.0] * len(x))]
    targets = [Fraction(value) for value in y]
    starts: list[int] = []
    ends: list[int] = []
    weight_sums: list[Fraction] = []
    target_sums: list[Fraction] = []

    for i in range(len(x)):
        starts.append(i)
        ends.append(i)
        weight_sums.append(weights[i])
        target_sums.append(weights[i] * targets[i])
        while len(starts) >= 2:
            left = len(starts) - 2
            right = left + 1
            left_mean = target_sums[left] / weight_sums[left]
            right_mean = target_sums[right] / weight_sums[right]
            if left_mean < right_mean:
                break
            ends[left] = ends[right]
            weight_sums[left] += weight_sums[right]
            target_sums[left] += target_sums[right]
            del starts[right], ends[right], weight_sums[right], target_sums[right]

    fitted = [0.0] * len(x)
    boundaries = []
    for start, end, target_sum, weight_sum in zip(
        starts, ends, target_sums, weight_sums
    ):
        value = float(target_sum / weight_sum)
        boundaries.append((start, end))
        for index in range(start, end + 1):
            fitted[index] = value
    return fitted, boundaries


def run_unit_tests() -> dict:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    duration = time.perf_counter() - started
    log = completed.stdout + completed.stderr
    (ARTIFACTS / "unittest.log").write_text(log, encoding="utf-8")
    passed = completed.returncode == 0 and "OK" in log
    return {
        "name": "unittest-contract-suite",
        "passed": passed,
        "duration_seconds": round(duration, 3),
        "detail": "14 stdlib unittest cases; full log artifacts/unittest.log",
    }


def run_deterministic_traps() -> dict:
    checks: list[dict] = []

    x = [0, 1, 2, 3, 4]
    y = [0.9, 0.1, 0.2, 0.8, 0.7]
    w = [1, 2, 1, 3, 100]
    full = fit_monotonic(x, y, w, weight_sources=["a", "a", "a", "b", "tail"])
    expected = [0.325, 0.325, 0.325, 72.4 / 103, 72.4 / 103]
    max_error = max(abs(a - b) for a, b in zip(full.fitted_values, expected))
    checks.append(
        {
            "name": "known-fold-weighted-pava",
            "passed": max_error < 1e-12 and len(full.violations) == 3,
            "max_abs_error": max_error,
            "segments": [(s.start_index, s.end_index) for s in full.segments],
            "violation_positions": [v.position for v in full.violations],
        }
    )

    session = MonotonicCalibrationSession(job_id="acceptance-trap")
    session.add_batch(x[:3], y[:3], w[:3], source_id="shard-0")
    checkpoint = session.suspend("acceptance-interruption")
    restored = MonotonicCalibrationSession.from_checkpoint(checkpoint)
    restored.add_batch(x[3:], y[3:], w[3:], source_id="shard-1")
    recovered = restored.finish()
    recovered_signature = [
        (s.start_index, s.end_index, s.stable_id, s.value, s.weight_sum)
        for s in recovered.segments
    ]
    full_signature = [
        (s.start_index, s.end_index, s.stable_id, s.value, s.weight_sum)
        for s in full.segments
    ]
    checks.append(
        {
            "name": "recovery-matches-full-batch",
            "passed": (
                recovered.fitted_values == full.fitted_values
                and recovered_signature == full_signature
                and recovered.interruption["recovery_count"] == 1
            ),
            "recovery": recovered.interruption,
        }
    )

    extreme_x = [0.0, 0.25, 0.5, 0.75, 1.0]
    extreme_y = [0.0, 1.0, 1.0, 0.0, 0.25]
    extreme_w = [1e-300, 1e-12, 1.0, 1.0, 1e12]
    extreme = fit_monotonic(extreme_x, extreme_y, extreme_w)
    tail_segment = extreme.segments[-1]
    checks.append(
        {
            "name": "extreme-weights-and-high-weight-tail",
            "passed": (
                extreme.monotonicity["is_monotonic"]
                and tail_segment.weight_sum > 1e11
                and abs(tail_segment.value - 0.25) < 1e-10
                and extreme.fitted_values[-1] == tail_segment.value
            ),
            "last_segment_weight": tail_segment.weight_sum,
            "last_segment_value": tail_segment.value,
        }
    )

    empty = fit_monotonic([], [])
    checks.append(
        {
            "name": "empty-batch-contract",
            "passed": (
                empty.n_samples == 0
                and empty.segments == []
                and empty.predictions == []
                and empty.monotonicity["is_monotonic"]
            ),
        }
    )

    return {
        "name": "deterministic-edge-traps",
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def run_random_contract_audit(cases: int = 120) -> dict:
    rng = random.Random(41750072)
    feature_pool = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0]
    worst_reference_error = 0.0
    worst_chunk_error = 0.0
    identity_mismatches = 0
    checked_samples = 0

    for case in range(cases):
        n = rng.randint(1, 260)
        x = sorted(rng.choice(feature_pool) for _ in range(n))
        y = [rng.random() for _ in range(n)]
        w = (
            [rng.choice([1e-3, 0.1, 0.5, 1.0, 2.0, 9.0, 1e3]) for _ in range(n)]
            if case % 2 == 0
            else None
        )
        full = fit_monotonic(x, y, w)
        reference_fitted, reference_boundaries = exact_reference(x, y, w)
        worst_reference_error = max(
            worst_reference_error,
            max(abs(a - b) for a, b in zip(full.fitted_values, reference_fitted)),
        )
        full_boundaries = [(s.start_index, s.end_index) for s in full.segments]
        if full_boundaries != reference_boundaries:
            identity_mismatches += 1

        cuts = sorted({0, n, rng.randrange(n + 1), rng.randrange(n + 1)})
        sizes = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)]
        session = MonotonicCalibrationSession(job_id=f"audit-{case}")
        offset = 0
        recovery_index = rng.randrange(len(sizes))
        recovered: MonotonicCalibrationSession | None = None
        for chunk_index, size in enumerate(sizes):
            end = min(n, offset + size)
            if size:
                session.add_batch(
                    x[offset:end],
                    y[offset:end],
                    None if w is None else w[offset:end],
                    source_id=f"audit-shard-{chunk_index}",
                )
            offset = end
            if chunk_index == recovery_index:
                checkpoint = session.suspend(f"audit-crash-{case}")
                session = MonotonicCalibrationSession.from_checkpoint(checkpoint)
        chunked = session.finish()
        worst_chunk_error = max(
            worst_chunk_error,
            max(
                abs(a - b)
                for a, b in zip(chunked.fitted_values, full.fitted_values)
            ),
        )
        chunk_signature = [
            (s.start_index, s.end_index, s.stable_id, s.value, s.weight_sum)
            for s in chunked.segments
        ]
        full_signature = [
            (s.start_index, s.end_index, s.stable_id, s.value, s.weight_sum)
            for s in full.segments
        ]
        if chunk_signature != full_signature:
            identity_mismatches += 1
        checked_samples += n

    passed = (
        worst_reference_error < 1e-8
        and worst_chunk_error == 0.0
        and identity_mismatches == 0
    )
    return {
        "name": "random-high-precision-and-recovery-audit",
        "passed": passed,
        "cases": cases,
        "checked_samples": checked_samples,
        "worst_reference_abs_error": worst_reference_error,
        "worst_chunk_vs_full_abs_error": worst_chunk_error,
        "identity_mismatches": identity_mismatches,
        "tolerance": 1e-8,
    }


def main() -> int:
    started = time.perf_counter()
    unit_check = run_unit_tests()
    trap_check = run_deterministic_traps()
    random_check = run_random_contract_audit()
    benchmark_report = run_benchmark(n=1_000_000, rounds=3, chunk_count=100)
    (ARTIFACTS / "benchmark-report.json").write_text(
        json.dumps(benchmark_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    performance_check = {
        "name": "throughput-gate-800k-samples-per-second",
        "passed": benchmark_report["gate_passed"]
        and benchmark_report["stream_add_samples_per_second"] >= 800_000,
        "stream_add_samples_per_second": benchmark_report[
            "stream_add_samples_per_second"
        ],
        "core_pava_samples_per_second": benchmark_report[
            "core_pava_samples_per_second"
        ],
        "segment_count": benchmark_report["segment_count"],
        "violation_count": benchmark_report["violation_count"],
        "gate": 800_000,
    }

    checks = [unit_check, trap_check, random_check, performance_check]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(check["passed"] for check in checks),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "checks": checks,
        "artifacts": {
            "unittest_log": "artifacts/unittest.log",
            "benchmark_report": "artifacts/benchmark-report.json",
        },
    }
    (ARTIFACTS / "acceptance-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
