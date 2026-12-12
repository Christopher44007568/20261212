"""Deterministic throughput and workspace benchmark for the streaming kernel."""

from __future__ import annotations
import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from .core import compute_distance_correlation
from .native import compute_native

REQUIRED_PAIRS_PER_SECOND = 300_000
WORKSPACE_RATIO_LIMIT = 0.25


def generate_flat_pair(n: int, x_dim: int, y_dim: int, seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    x = [rng.gauss(0.0, 1.0) for _ in range(n * x_dim)]
    y = [rng.gauss(0.0, 1.0) for _ in range(n * y_dim)]
    return x, y


def _time_kernel(x: list[float], y: list[float], n: int, p: int, q: int, threads: int) -> tuple[float, dict[str, Any]]:
    start = time.perf_counter()
    stats = compute_native(x, n, p, y, q, threads=threads)
    elapsed = time.perf_counter() - start
    return elapsed, stats


def run_benchmark(
    n: int = 2048,
    x_dim: int = 16,
    y_dim: int = 8,
    repeats: int = 7,
    warmup: int = 1,
    threads: int = 1,
    seed: int = 50070,
) -> dict[str, Any]:
    if n < 2:
        raise ValueError("benchmark requires n >= 2")
    x_flat, y_flat = generate_flat_pair(n, x_dim, y_dim, seed)
    x_rows = [x_flat[i * x_dim:(i + 1) * x_dim] for i in range(n)]
    y_rows = [y_flat[i * y_dim:(i + 1) * y_dim] for i in range(n)]
    unordered_pairs = n * (n - 1) // 2
    ordered_scans_per_pass = n * n

    for _ in range(warmup):
        _time_kernel(x_flat, y_flat, n, x_dim, y_dim, threads)

    kernel_times: list[float] = []
    kernel_stats: dict[str, Any] = {}
    for _ in range(repeats):
        elapsed, stats = _time_kernel(x_flat, y_flat, n, x_dim, y_dim, threads)
        kernel_times.append(elapsed)
        kernel_stats = stats

    end_to_end_times: list[float] = []
    end_result = None
    for _ in range(max(3, repeats // 2)):
        start = time.perf_counter()
        end_result = compute_distance_correlation(
            x_rows,
            y_rows,
            threads=threads,
            backend="native",
        )
        end_to_end_times.append(time.perf_counter() - start)

    kernel_median = statistics.median(kernel_times)
    kernel_best = min(kernel_times)
    e2e_median = statistics.median(end_to_end_times)
    e2e_best = min(end_to_end_times)
    kernel_pair_rate_median = unordered_pairs / kernel_median
    kernel_pair_rate_best = unordered_pairs / kernel_best
    e2e_pair_rate_median = unordered_pairs / e2e_median

    workspace_ratio = float(end_result.workspace["kernel_scratch_ratio_to_n_squared"]) if end_result else 0.0
    passed_speed = kernel_pair_rate_median >= REQUIRED_PAIRS_PER_SECOND
    passed_memory = workspace_ratio < WORKSPACE_RATIO_LIMIT

    return {
        "schema": "dcor-benchmark-v1",
        "passed": passed_speed and passed_memory,
        "passed_speed_gate": passed_speed,
        "passed_workspace_gate": passed_memory,
        "required_pairs_per_second": REQUIRED_PAIRS_PER_SECOND,
        "workspace_ratio_limit": WORKSPACE_RATIO_LIMIT,
        "config": {
            "n": n,
            "x_dimension": x_dim,
            "y_dimension": y_dim,
            "repeats": repeats,
            "warmup": warmup,
            "threads": threads,
            "seed": seed,
            "pair_counting": "unordered_sample_pairs",
            "unordered_sample_pairs": unordered_pairs,
            "ordered_pair_scans_per_two_passes": 2 * ordered_scans_per_pass,
        },
        "kernel": {
            "times_seconds": kernel_times,
            "median_seconds": kernel_median,
            "best_seconds": kernel_best,
            "median_pairs_per_second": kernel_pair_rate_median,
            "best_pairs_per_second": kernel_pair_rate_best,
            "median_distance_vector_evaluations_per_second": (
                4 * ordered_scans_per_pass / kernel_median
            ),
            "result_value": kernel_stats.get("value"),
            "status_code": kernel_stats.get("status_code"),
            "backend": kernel_stats.get("backend"),
        },
        "end_to_end": {
            "times_seconds": end_to_end_times,
            "median_seconds": e2e_median,
            "best_seconds": e2e_best,
            "median_pairs_per_second": e2e_pair_rate_median,
            "result_value": end_result.distance_correlation if end_result else None,
            "workspace_ratio_to_n_squared": workspace_ratio,
            "distance_matrix_allocated": False,
        },
        "environment": {
            "python": __import__("sys").version.split()[0],
            "cpu_count": __import__("os").cpu_count(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distance correlation performance benchmark")
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--x-dim", type=int, default=16)
    parser.add_argument("--y-dim", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--json-out", default="artifacts/benchmark-report.json")
    parser.add_argument("--check", action="store_true", help="exit nonzero when gates fail")
    args = parser.parse_args(argv)

    report = run_benchmark(
        n=args.n,
        x_dim=args.x_dim,
        y_dim=args.y_dim,
        repeats=args.repeats,
        threads=args.threads,
    )
    output_path = Path(args.json_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "kernel_median_pairs_per_second": report["kernel"]["median_pairs_per_second"],
        "end_to_end_median_pairs_per_second": report["end_to_end"]["median_pairs_per_second"],
        "workspace_ratio": report["end_to_end"]["workspace_ratio_to_n_squared"],
        "report": str(output_path),
    }, ensure_ascii=False, indent=2))
    if args.check and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
