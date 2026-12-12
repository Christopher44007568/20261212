#!/usr/bin/env python3
"""Benchmark the sharded Tensor Train reconstruction end-to-end."""

from __future__ import annotations

import argparse
import array
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tt_reconstruct import (
    Tensor,
    contiguous_ranges,
    reconstruct_train_tensor,
    slice_core_into_fragments,
)
from tt_reconstruct.tensor import product

ROOT = Path(__file__).resolve().parent


def build_sharded_scenario(
    dims: tuple[int, ...] = (100, 100, 100),
    ranks: tuple[int, ...] = (1, 6, 6, 1),
    *,
    workers: int = 7,
    seed: int = 20261212,
    shuffle: bool = True,
) -> tuple[list[Tensor], list[Any], dict[str, Any]]:
    rng = random.Random(seed)
    cores: list[Tensor] = []
    for index, dimension in enumerate(dims):
        left_rank = ranks[index]
        right_rank = ranks[index + 1]
        values = [
            rng.uniform(-1.0, 1.0)
            for _ in range(left_rank * dimension * right_rank)
        ]
        cores.append(Tensor(array.array("d", values),
                            (left_rank, dimension, right_rank)))

    fragments: list[Any] = []
    split_info = []
    for index, core in enumerate(cores):
        dimension = dims[index]
        ranges = contiguous_ranges(
            dimension, workers=min(workers, max(1, dimension))
        )
        split_info.append({
            "dimension_index": index,
            "dimension": dimension,
            "ranges": ranges,
            "shard_count": len(ranges),
        })
        fragments.extend(
            slice_core_into_fragments(
                core,
                ranges,
                core_id=f"core-{index}",
                dimension_index=index,
                node_ids=[f"node-{node}" for node in range(workers)],
            )
        )
    if shuffle:
        rng.shuffle(fragments)
    metadata = {
        "dims": list(dims),
        "ranks": list(ranks),
        "workers": workers,
        "seed": seed,
        "element_count": product(dims),
        "fragment_count": len(fragments),
        "splits": split_info,
    }
    return cores, fragments, metadata


def run_benchmark(
    dims: tuple[int, ...] = (100, 100, 100),
    ranks: tuple[int, ...] = (1, 6, 6, 1),
    *,
    runs: int = 5,
    workers: int = 7,
    threshold_elements_per_second: float = 1_000_000.0,
    auxiliary_ratio_limit: float = 0.30,
) -> dict[str, Any]:
    _cores, fragments, metadata = build_sharded_scenario(
        dims, ranks, workers=workers
    )

    # One warm-up also triggers any lazy native loading/build path.
    warm = reconstruct_train_tensor(
        fragments, dimensions=list(dims), ranks=list(ranks),
        nan_policy="isolate",
    )
    run_records = []
    last_result = warm
    for _ in range(runs):
        started = time.perf_counter()
        result = reconstruct_train_tensor(
            fragments, dimensions=list(dims), ranks=list(ranks),
            nan_policy="isolate",
        )
        wall_seconds = time.perf_counter() - started
        last_result = result
        run_records.append({
            "wall_seconds": wall_seconds,
            "elements_per_second_wall": metadata["element_count"] / wall_seconds,
            "forward_seconds": result.stats["forward_seconds"],
            "backward_seconds": result.stats["backward_seconds"],
            "elements_per_second_forward": result.stats[
                "elements_per_second_forward"
            ],
            "elements_per_second_full_kernel": result.stats[
                "elements_per_second_full"
            ],
            "kernel": result.stats["kernel"],
        })

    rates = [record["elements_per_second_wall"] for record in run_records]
    best_rate = max(rates)
    median_rate = sorted(rates)[len(rates) // 2]
    auxiliary_bytes = int(last_result.stats["auxiliary_bytes"])
    output_bytes = int(last_result.tensor.nbytes)
    auxiliary_ratio = auxiliary_bytes / output_bytes if output_bytes else 0.0

    dense = reconstruct_train_tensor(
        _cores, dimensions=list(dims), ranks=list(ranks),
        nan_policy="propagate", compute_gradients=False,
    )
    max_diff = max(
        abs(a - b) for a, b in zip(last_result.tensor.data, dense.tensor.data)
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "runs": run_records,
        "best_elements_per_second_wall": best_rate,
        "median_elements_per_second_wall": median_rate,
        "threshold_elements_per_second": threshold_elements_per_second,
        "throughput_pass": median_rate >= threshold_elements_per_second,
        "output_bytes": output_bytes,
        "auxiliary_bytes": auxiliary_bytes,
        "auxiliary_ratio": auxiliary_ratio,
        "auxiliary_ratio_limit": auxiliary_ratio_limit,
        "memory_pass": auxiliary_ratio < auxiliary_ratio_limit,
        "sharded_vs_dense_max_abs_diff": max_diff,
        "accuracy_pass": max_diff < 1e-6,
        "kernel": last_result.stats["kernel"],
        "native_available": last_result.stats["native_available"],
        "overall_pass": (
            median_rate >= threshold_elements_per_second
            and auxiliary_ratio < auxiliary_ratio_limit
            and max_diff < 1e-6
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", default="100,100,100")
    parser.add_argument("--ranks", default="1,6,6,1")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    args = parser.parse_args()

    dims = tuple(int(value) for value in args.dims.split(","))
    ranks = tuple(int(value) for value in args.ranks.split(","))
    report = run_benchmark(
        dims, ranks, runs=args.runs, workers=args.workers
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output_path),
        "best_elements_per_second": report["best_elements_per_second_wall"],
        "median_elements_per_second": report["median_elements_per_second_wall"],
        "auxiliary_ratio": report["auxiliary_ratio"],
        "max_abs_diff": report["sharded_vs_dense_max_abs_diff"],
        "overall_pass": report["overall_pass"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
