"""Deterministic throughput and state-growth benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from .pava import PavaEngine
from .session import MonotonicCalibrationSession


def generate_workload(n: int, seed: int = 20261212) -> tuple[list[float], list[float], list[float]]:
    """Generate a sorted-score workload with folds and a high-weight tail."""
    if n <= 1:
        return [0.0], [0.5], [1.0]

    features = [i / (n - 1) for i in range(n)]
    targets: list[float] = []
    state = seed & 0x7FFFFFFF
    for i in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        random_unit = state / 0x7FFFFFFF
        trend = i / (n - 1)
        target = 0.08 + 0.84 * trend + 0.18 * (random_unit - 0.5)
        if i % 97 == 0:
            target -= 0.28
        targets.append(min(1.0, max(0.0, target)))

    weights = [1.0] * n
    weights[-1] = 1.0e6
    return features, targets, weights


def _median_rate(samples: list[float], n: int) -> float:
    return n / statistics.median(samples)


def run_benchmark(n: int = 1_000_000, rounds: int = 3, chunk_count: int = 100) -> dict[str, Any]:
    features, targets, weights = generate_workload(n)
    core_times: list[float] = []
    add_times: list[float] = []
    finish_times: list[float] = []
    total_times: list[float] = []
    segment_counts: list[int] = []
    violation_counts: list[int] = []

    for _ in range(rounds):
        engine = PavaEngine(merge_equal=True)
        started = time.perf_counter()
        engine.add_batch(features, targets, weights, source_id="benchmark-shard")
        core_time = time.perf_counter() - started
        core_times.append(core_time)
        segment_counts.append(engine.block_count_live)
        violation_counts.append(len(engine.violation_records))

        session = MonotonicCalibrationSession(job_id="benchmark")
        chunk_size = max(1, (n + chunk_count - 1) // chunk_count)
        started_add = time.perf_counter()
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            session.add_batch(
                features[start:end],
                targets[start:end],
                weights[start:end],
                source_id=f"chunk-{start // chunk_size:04d}",
                batch_id=f"bench-{start // chunk_size:04d}",
            )
        add_time = time.perf_counter() - started_add

        started_finish = time.perf_counter()
        fit = session.finish()
        finish_time = time.perf_counter() - started_finish
        add_times.append(add_time)
        finish_times.append(finish_time)
        total_times.append(add_time + finish_time)

    report = {
        "n_samples": n,
        "rounds": rounds,
        "chunk_count": chunk_count,
        "workload": "deterministic-lcg-sorted-scores-with-periodic-folds-and-1e6-tail-weight",
        "segment_count": segment_counts[0],
        "violation_count": violation_counts[0],
        "core_pava_median_seconds": statistics.median(core_times),
        "stream_add_median_seconds": statistics.median(add_times),
        "finish_median_seconds": statistics.median(finish_times),
        "end_to_end_median_seconds": statistics.median(total_times),
        "core_pava_samples_per_second": _median_rate(core_times, n),
        "stream_add_samples_per_second": _median_rate(add_times, n),
        "end_to_end_samples_per_second": _median_rate(total_times, n),
        "performance_gate_samples_per_second": 800_000,
        "gate_passed": _median_rate(add_times, n) >= 800_000,
        "machine": {
            "python": __import__("sys").version.split()[0],
            "processor_count": __import__("os").cpu_count(),
        },
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark monotonic calibration PAVA")
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--chunks", type=int, default=100)
    parser.add_argument("--output", type=str, default="artifacts/benchmark-report.json")
    args = parser.parse_args(argv)

    report = run_benchmark(args.n, args.rounds, args.chunks)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
