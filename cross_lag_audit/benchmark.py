"""Deterministic performance contract for timestamp-scale lag scanning."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

from .scanner import scan_lags

GATE_ALIGNED_PAIRS_PER_SECOND = 2_000_000.0


def _deterministic_value(index: int) -> float:
    # Fixed LCG-style pseudo-random signal.  Generation is outside timing.
    state = (index * 1103515245 + 12345) & 0x7FFFFFFF
    return state / 2147483647.0


def build_scale_workload(target_pairs: int = 4_000_000) -> dict[str, Any]:
    lag_min = -32
    lag_max = 32
    lag_count = lag_max - lag_min + 1
    right_period_ticks = 4
    delay_ticks = 12
    right_count = max(1_000, int(math.ceil(target_pairs / lag_count)))
    # The metric stream starts at lag_max and the log grid extends beyond the
    # last metric time plus lag_max.  Therefore every one of the 65 candidate
    # lags has a real integer-second identity match for every metric sample.
    right_time_origin = lag_max
    left_count = right_period_ticks * right_count + 2 * lag_max + 96

    left_times = list(range(left_count))
    left_values = [_deterministic_value(index) for index in range(left_count)]
    right_times = [right_time_origin + right_period_ticks * j for j in range(right_count)]
    right_values: list[float] = []
    for time_key in right_times:
        source_index = time_key - delay_ticks
        if source_index >= 0:
            # The metric stream is the log signal delayed by 12 common ticks,
            # sampled every four ticks.  Positive scaling is not applied here;
            # invariant tests cover scaling separately.
            right_values.append(left_values[source_index])
        else:
            right_values.append(0.0)

    return {
        "left": {"times": left_times, "values": left_values},
        "right": {"times": right_times, "values": right_values},
        "options": {
            "lag_min": lag_min,
            "lag_max": lag_max,
            "alignment": "time",
            "time_unit": "s",
            "tick_seconds": 1,
            "duplicate_policy": "ordered_occurrence",
            "backend": "auto",
        },
        "metadata": {
            "left_count": left_count,
            "right_count": right_count,
            "left_sampling_scale_seconds": 1,
            "right_sampling_scale_seconds": right_period_ticks,
            "expected_best_lag": delay_ticks,
            "lag_count": lag_count,
            "target_aligned_pairs": target_pairs,
            "theoretical_aligned_pairs": lag_count * right_count,
            "right_time_origin_ticks": right_time_origin,
        },
    }


def run_benchmark(planned_pairs: int = 4_000_000, rounds: int = 5) -> dict[str, Any]:
    workload = build_scale_workload(planned_pairs)
    options = dict(workload["options"])
    left = workload["left"]
    right = workload["right"]

    # Load and compile the native library before timing.
    from .native import load_library

    load_library()

    round_reports: list[dict[str, Any]] = []
    throughputs: list[float] = []
    for round_index in range(1, rounds + 1):
        started = time.perf_counter()
        report = scan_lags(left, right, **options)
        elapsed = time.perf_counter() - started
        aligned_pairs = int(report.summary["total_aligned_pairs"])
        throughput = aligned_pairs / elapsed if elapsed > 0 else math.inf
        throughputs.append(throughput)
        round_reports.append(
            {
                "round": round_index,
                "elapsed_seconds": elapsed,
                "aligned_pairs": aligned_pairs,
                "throughput_aligned_pairs_per_second": throughput,
                "best_lag": report.best_lag,
                "best_coefficient": report.best_coefficient,
                "backend": report.backend,
                "lag_count": len(report.lags),
                "passed_expected_best": report.best_lag
                == workload["metadata"]["expected_best_lag"],
            }
        )

    median_throughput = statistics.median(throughputs)
    minimum_throughput = min(throughputs)
    expected_best_every_round = all(item["passed_expected_best"] for item in round_reports)
    passed = median_throughput >= GATE_ALIGNED_PAIRS_PER_SECOND and expected_best_every_round

    return {
        "task": "cross-lag-audit-performance",
        "gate_aligned_pairs_per_second": GATE_ALIGNED_PAIRS_PER_SECOND,
        "planned_pairs": planned_pairs,
        "rounds": rounds,
        "workload": workload["metadata"],
        "rounds_detail": round_reports,
        "median_throughput_aligned_pairs_per_second": median_throughput,
        "minimum_throughput_aligned_pairs_per_second": minimum_throughput,
        "state_growth": "O(lag_count)",
        "active_lag_count": workload["options"]["lag_max"] - workload["options"]["lag_min"] + 1,
        "cpu_count": __import__("os").cpu_count(),
        "passed": passed,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run cross-lag performance benchmark")
    parser.add_argument("--pairs", type=int, default=4_000_000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", default="artifacts/benchmark-report.json")
    args = parser.parse_args(argv)

    report = run_benchmark(planned_pairs=args.pairs, rounds=args.rounds)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
