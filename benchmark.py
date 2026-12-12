#!/usr/bin/env python3
"""Throughput benchmark for the scale internal-consistency auditor.

The timed path includes catalog identity reconciliation, per-rating reverse
identity/version checks, questionnaire fingerprint deduplication, O(k²) pair
accumulation, covariance/alpha construction, and JSON-ready report creation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import resource
import statistics
import sys
import time
from pathlib import Path

from scale_audit import audit_shards

ROOT = Path(__file__).resolve().parent
DEFAULT_REPORT = ROOT / "artifacts" / "benchmark-report.json"


def build_workload(
    *,
    questionnaire_count: int,
    item_count: int,
    duplicate_count: int,
    seed: int = 20261212,
) -> tuple[list[dict], list[list[dict]], list[dict]]:
    rng = random.Random(seed)
    item_ids = [f"item_{index:02d}" for index in range(item_count)]
    reverse_positions = {3, max(0, item_count // 5), max(0, item_count * 3 // 5)}
    reverse_positions.discard(0)
    items = [
        {
            "item_id": item_ids[index],
            "version": f"v{index % 3 + 1}.0",
            "reverse": index in reverse_positions,
            "scale_min": 1,
            "scale_max": 5,
        }
        for index in range(item_count)
    ]
    version_map = {spec["item_id"]: spec["version"] for spec in items}

    records: list[dict] = []
    for questionnaire_index in range(questionnaire_count):
        scores = [rng.randint(1, 5) for _ in range(item_count)]
        records.append(
            {
                "questionnaire_id": f"Q{questionnaire_index:08d}",
                "responses": dict(zip(item_ids, scores)),
                "item_versions": version_map,
            }
        )

    for _ in range(duplicate_count):
        original = records[rng.randrange(questionnaire_count)]
        records.append(dict(original))

    shard_count = max(1, min(64, len(records)))
    shard_size = (len(records) + shard_count - 1) // shard_count
    shards = [
        records[start : min(len(records), start + shard_size)]
        for start in range(0, len(records), shard_size)
    ]
    rng.shuffle(shards)
    return items, records, shards


def run_benchmark(
    *,
    questionnaire_count: int = 100_000,
    item_count: int = 20,
    duplicate_count: int = 10_000,
    iterations: int = 5,
    threshold_ratings_per_second: int = 800_000,
) -> dict:
    items, records, shards = build_workload(
        questionnaire_count=questionnaire_count,
        item_count=item_count,
        duplicate_count=duplicate_count,
    )
    rating_cells = len(records) * item_count

    # Correctness smoke on the full-shaped workload before timing repeats.
    smoke = audit_shards(shards, items=items)
    if smoke.status not in {"ok", "zero_total_variance"}:
        raise RuntimeError(f"unexpected benchmark audit status: {smoke.status}")
    if smoke.coefficient is not None and not isinstance(smoke.coefficient, float):
        raise RuntimeError("coefficient was not produced as a float")
    smoke.to_json()

    ingestion_seconds: list[float] = []
    serialization_seconds: list[float] = []
    for _ in range(iterations):
        gc.collect()
        start = time.perf_counter()
        report = audit_shards(shards, items=items)
        ingestion_elapsed = time.perf_counter() - start

        start_json = time.perf_counter()
        rendered = report.to_json(indent=None)
        serialization_elapsed = time.perf_counter() - start_json
        if not rendered:
            raise RuntimeError("empty JSON report")

        ingestion_seconds.append(ingestion_elapsed)
        serialization_seconds.append(serialization_elapsed)

    throughput = [rating_cells / seconds for seconds in ingestion_seconds]
    median_throughput = statistics.median(throughput)
    slowest_throughput = min(throughput)

    report = {
        "benchmark": "scale_audit.rating_ingestion",
        "questionnaires_unique": questionnaire_count,
        "duplicate_questionnaire_records": duplicate_count,
        "raw_questionnaire_records": len(records),
        "item_count": item_count,
        "rating_cells_processed": rating_cells,
        "pair_accumulator_count": smoke.pair_accumulator_count,
        "identity_checks": smoke.reverse_identity_check_count,
        "version_checks": smoke.item_version_check_count,
        "iterations": iterations,
        "threshold_ratings_per_second": threshold_ratings_per_second,
        "ingestion_seconds_each": ingestion_seconds,
        "serialization_seconds_each": serialization_seconds,
        "throughput_ratings_per_second_each": throughput,
        "median_throughput_ratings_per_second": median_throughput,
        "slowest_throughput_ratings_per_second": slowest_throughput,
        "passed_median": median_throughput >= threshold_ratings_per_second,
        "passed_each_iteration": all(
            value >= threshold_ratings_per_second for value in throughput
        ),
        "final_status": smoke.status,
        "final_coefficient": smoke.coefficient,
        "valid_questionnaire_count": smoke.valid_questionnaire_count,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questionnaires", nargs="?", type=int, default=100_000)
    parser.add_argument("items", nargs="?", type=int, default=20)
    parser.add_argument("iterations", nargs="?", type=int, default=5)
    parser.add_argument("--duplicates", type=int, default=10_000)
    parser.add_argument("--threshold", type=int, default=800_000)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    report = run_benchmark(
        questionnaire_count=args.questionnaires,
        item_count=args.items,
        duplicate_count=args.duplicates,
        iterations=args.iterations,
        threshold_ratings_per_second=args.threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"ratings={report['rating_cells_processed']} "
        f"median={report['median_throughput_ratings_per_second']:,.0f}/s "
        f"slowest={report['slowest_throughput_ratings_per_second']:,.0f}/s "
        f"threshold={args.threshold:,} "
        f"passed_median={report['passed_median']}"
    )
    print(f"report written to {args.output}")
    return 0 if report["passed_median"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
