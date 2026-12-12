#!/usr/bin/env python3
"""Throughput and bounded-state benchmark for the native dense path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "build" / "stable_hac_native"
ARTIFACTS = ROOT / "artifacts"


def ensure_native() -> None:
    if shutil.which("g++") is None:
        raise RuntimeError("g++ is required for the native benchmark")
    subprocess.run(["make", str(NATIVE.relative_to(ROOT))], cwd=ROOT, check=True)


def run_once(nodes: int, ties: bool) -> dict:
    command = [str(NATIVE), "bench", "--n", str(nodes)]
    if ties:
        command.append("--ties")
    started = time.perf_counter()
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    wall_seconds = time.perf_counter() - started
    result = json.loads(process.stdout)
    result["wall_seconds"] = wall_seconds
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--output", default=str(ARTIFACTS / "benchmark-report.json"))
    args = parser.parse_args(argv)
    ensure_native()
    runs = [run_once(args.nodes, ties=False) for _ in range(args.repeat)]
    tie_runs = [run_once(args.nodes, ties=True) for _ in range(args.repeat)]
    unique_rates = [run["unique_pairs_per_second"] for run in runs]
    evaluated_rates = [run["evaluated_pairs_per_second"] for run in runs]
    tie_unique_rates = [run["unique_pairs_per_second"] for run in tie_runs]
    storage_ratios = [run["storage_ratio"] for run in runs + tie_runs]
    median_unique = statistics.median(unique_rates)
    median_evaluated = statistics.median(evaluated_rates)
    median_tie_unique = statistics.median(tie_unique_rates)
    max_storage = max(storage_ratios)
    tail_complete = all(run["tail_edges_flushed"] for run in runs + tie_runs)
    merge_complete = all(
        run["output_edges"] == args.nodes - 1 and run["roots"] == 1
        for run in runs + tie_runs
    )
    report = {
        "schema_version": "stable-hac-benchmark/1",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "nodes": args.nodes,
            "repeat": args.repeat,
            "unique_distance_pairs": args.nodes * (args.nodes - 1) // 2,
        },
        "ordinary": runs,
        "tie_heavy": tie_runs,
        "summary": {
            "median_unique_pairs_per_second": median_unique,
            "median_evaluated_pairs_per_second": median_evaluated,
            "median_tie_unique_pairs_per_second": median_tie_unique,
            "max_storage_ratio": max_storage,
            "tail_edges_flushed": tail_complete,
            "complete_dense_merges": merge_complete,
        },
        "gates": {
            "min_unique_pairs_per_second": 2_000_000,
            "max_storage_ratio": 0.35,
            "require_tail_edges_flushed": True,
            "require_complete_dense_merges": True,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    passed = (
        median_unique >= 2_000_000
        and median_evaluated >= 2_000_000
        and median_tie_unique >= 2_000_000
        and max_storage <= 0.35
        and tail_complete
        and merge_complete
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "median_unique_pairs_per_second": median_unique,
                "median_evaluated_pairs_per_second": median_evaluated,
                "median_tie_unique_pairs_per_second": median_tie_unique,
                "max_storage_ratio": max_storage,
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

