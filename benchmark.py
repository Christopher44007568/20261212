#!/usr/bin/env python3
"""Throughput and bounded-storage benchmark for the native spline kernel."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "build" / "bench_cubic_spline"
ARTIFACTS = ROOT / "artifacts"


def ensure_native() -> None:
    subprocess.run(["make", str(NATIVE.relative_to(ROOT))], cwd=ROOT, check=True)


def run_once(points: int, queries: int) -> dict[str, object]:
    command = [str(NATIVE), "--n", str(points), "--queries", str(queries)]
    started = time.perf_counter()
    process = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    wall = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(process.stderr.strip() or process.stdout.strip())
    result = json.loads(process.stdout)
    result["wall_seconds"] = wall
    result["command"] = command
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--queries", type=int, default=12_000_000)
    parser.add_argument(
        "--points", default="1024,4096,8192",
        help="comma-separated control point counts",
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--output", default=str(ARTIFACTS / "benchmark-report.json")
    )
    args = parser.parse_args(argv)
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    point_counts = [int(value) for value in args.points.split(",") if value]
    if not point_counts:
        raise SystemExit("--points must contain at least one count")

    ensure_native()
    runs: list[dict[str, object]] = []
    for points in point_counts:
        for _ in range(args.repeat):
            runs.append(run_once(points, args.queries))

    rates = [float(run["queries_per_second"]) for run in runs]
    median_rate = statistics.median(rates)
    minimum_rate = min(rates)
    bytes_per_control = [
        float(run["bytes_per_control"]) for run in runs
    ]
    memory_ratio = max(bytes_per_control) / min(bytes_per_control)
    peak_rss = [int(run["peak_rss_kib"]) for run in runs]
    rss_ratio = max(peak_rss) / max(1, min(peak_rss))
    boundary_checks = sum(int(run["boundary_checks"]) for run in runs)
    dense_checks = sum(int(run["dense_checks"]) for run in runs)
    duplicate_groups = min(int(run["duplicate_groups"]) for run in runs)
    empty_intervals = min(int(run["empty_intervals"]) for run in runs)
    ownership_checks = sum(int(run["ownership_checks"]) for run in runs)

    passed = (
        median_rate >= 10_000_000.0
        and minimum_rate >= 10_000_000.0
        and memory_ratio < 1.05
        and rss_ratio < 2.0
        and boundary_checks > 0
        and dense_checks > 0
        and duplicate_groups > 0
        and empty_intervals > 0
        and ownership_checks == sum(int(run["queries"]) for run in runs)
    )
    report = {
        "schema_version": "cubic-spline-benchmark/1",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "repeat": args.repeat,
            "queries_per_run": args.queries,
            "point_counts": point_counts,
        },
        "runs": runs,
        "summary": {
            "median_queries_per_second": median_rate,
            "minimum_queries_per_second": minimum_rate,
            "total_queries": ownership_checks,
            "bytes_per_control_min": min(bytes_per_control),
            "bytes_per_control_max": max(bytes_per_control),
            "bytes_per_control_ratio": memory_ratio,
            "peak_rss_kib_min": min(peak_rss),
            "peak_rss_kib_max": max(peak_rss),
            "peak_rss_ratio": rss_ratio,
            "boundary_checks": boundary_checks,
            "dense_checks": dense_checks,
            "duplicate_groups_min": duplicate_groups,
            "empty_intervals_min": empty_intervals,
        },
        "gates": {
            "min_queries_per_second": 10_000_000.0,
            "max_bytes_per_control_ratio": 1.05,
            "max_peak_rss_ratio": 2.0,
            "require_boundary_audit": True,
            "require_dense_queries": True,
            "require_empty_intervals": True,
        },
        "passed": passed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "median_queries_per_second": median_rate,
                "minimum_queries_per_second": minimum_rate,
                "bytes_per_control_ratio": memory_ratio,
                "peak_rss_ratio": rss_ratio,
                "report": str(output),
            },
            indent=2,
        )
    )
    if args.strict and not passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
