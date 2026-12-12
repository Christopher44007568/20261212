"""Reproducible throughput, identity, and workspace benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .chunking import BlockAssembler
from .native import native_available


def _spd(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    matrix = factor @ factor.T / n + np.eye(n) * n
    return 0.5 * (matrix + matrix.T)


def _ranges(n: int, chunk_count: int) -> list[tuple[int, int]]:
    chunk_count = max(1, chunk_count)
    width = max(1, (n + chunk_count - 1) // chunk_count)
    return [(start, min(start + width, n)) for start in range(0, n, width)]


def run_benchmark(
    *,
    n: int = 160,
    chunk_count: int = 7,
    runs: int = 5,
    seed: int = 20261212,
    native: bool | None = None,
    include_empty: bool = True,
) -> dict[str, Any]:
    matrix = _spd(n, seed)
    ranges = _ranges(n, chunk_count)
    use_native = native_available() if native is None else bool(native)
    warmup_assembler = BlockAssembler(n)
    for index, (start, stop) in enumerate(ranges):
        warmup_assembler.add_block(matrix[start:stop], start=start, stop=stop, block_id=f"chunk-{index}")
    if include_empty:
        warmup_assembler.add_empty("benchmark-empty-tail-guard", n, n)
    warmup_started = time.perf_counter()
    warmup = warmup_assembler.finalize(native=use_native)
    warmup_seconds = time.perf_counter() - warmup_started
    fingerprint = warmup.matrix_identity
    records: list[dict[str, Any]] = []
    for run in range(1, runs + 1):
        assembler = BlockAssembler(n, generation=f"benchmark-{run}")
        order = list(range(len(ranges)))
        if order:
            shift = (run - 1) % len(order)
            order = order[shift:] + order[:shift]
        for index in order:
            start, stop = ranges[index]
            assembler.add_block(
                matrix[start:stop],
                start=start,
                stop=stop,
                block_id=f"chunk-{index}",
            )
        if include_empty:
            assembler.add_empty("benchmark-empty-tail-guard", n, n)
        started = time.perf_counter()
        result = assembler.finalize(native=use_native)
        wall = time.perf_counter() - started
        elements = int(matrix.size)
        records.append(
            {
                "run": run,
                "wall_seconds": wall,
                "native_seconds": result.native_seconds,
                "elements": elements,
                "elements_per_second": elements / wall,
                "native_elements_per_second": elements / max(result.native_seconds, 1e-30),
                "workspace_to_input_ratio": result.workspace_ratio,
                "memory_contract_pass": result.workspace_ratio < 1.5,
                "jacobi_sweeps": result.jacobi_sweeps,
                "condition_number": result.condition_number,
                "output_symmetry_max_abs": result.output_symmetry_max_abs,
                "identity_max_abs_error": result.reconstruction_max_abs,
                "tail_complete": result.tail_complete,
                "empty_chunks_retained": list(result.empty_chunks_retained),
                "canonical_tail_range": list(result.canonical_tail_range or ()),
                "identity_fingerprint": result.matrix_identity,
                "identity_stable": result.matrix_identity == fingerprint,
                "method": result.method,
            }
        )
    rates = [record["elements_per_second"] for record in records]
    summary = {
        "median_wall_seconds": statistics.median(record["wall_seconds"] for record in records),
        "median_elements_per_second": statistics.median(rates),
        "min_elements_per_second": min(rates),
        "max_elements_per_second": max(rates),
        "max_workspace_to_input_ratio": max(record["workspace_to_input_ratio"] for record in records),
    }
    summary["throughput_pass"] = summary["min_elements_per_second"] >= 200_000
    summary["memory_pass"] = summary["max_workspace_to_input_ratio"] < 1.5
    summary["tail_and_symmetry_pass"] = all(
        record["tail_complete"]
        and record["output_symmetry_max_abs"] == 0.0
        and record["identity_stable"]
        for record in records
    )
    summary["passed"] = bool(
        summary["throughput_pass"] and summary["memory_pass"] and summary["tail_and_symmetry_pass"]
    )
    return {
        "schema_version": "misqrt-benchmark/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "gates": {
            "min_median_elements_per_second": 200_000.0,
            "max_workspace_to_input_ratio": 1.5,
            "require_tail_complete": True,
            "require_symmetric_output": True,
        },
        "workload": {
            "n": n,
            "matrix_elements": int(matrix.size),
            "chunk_count": len(ranges) + (1 if include_empty else 0),
            "chunk_ranges": [list(item) for item in ranges],
            "includes_empty_chunk": include_empty,
            "runs": runs,
            "native_requested": use_native,
        },
        "warmup": {
            "wall_seconds": warmup_seconds,
            "identity_fingerprint": fingerprint,
        },
        "runs": records,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=160)
    parser.add_argument("--chunks", type=int, default=7)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--python-path", action="store_true", help="disable the native kernel")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = run_benchmark(
        n=args.n,
        chunk_count=args.chunks,
        runs=args.runs,
        seed=args.seed,
        native=not args.python_path,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    if args.check and not report["summary"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

