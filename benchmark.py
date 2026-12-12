#!/usr/bin/env python3
"""Throughput benchmark for the PMF native batch rating path."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from pmf_training import FastPMFTrainer, PMFTrainer, PMFConfig

ROOT = Path(__file__).resolve().parent


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def generate_workload(records: int, entities: int) -> tuple[list[str], list[str], list[float]]:
    users: list[str] = []
    items: list[str] = []
    ratings: list[float] = []
    for index in range(records):
        block = index // entities
        user = index % entities
        item = (user + 17 * block) % entities
        users.append(f"u{user:06d}")
        items.append(f"i{item:06d}")
        ratings.append(1.0 + (index % 5))
    return users, items, ratings


def benchmark_fast(
    records: int,
    entities: int,
    rank: int,
    trials: int,
    warmup: int,
    seed: int,
) -> dict[str, Any]:
    users, items, ratings = generate_workload(records, entities)
    config = PMFConfig(
        rank=rank,
        learning_rate=0.01,
        factor_regularization=0.02,
        bias_regularization=0.02,
        init_scale=0.12,
        seed=seed,
    )

    warm_trainer = FastPMFTrainer(config)
    warm_count = min(warmup, records)
    warm_started = time.perf_counter()
    warm_report = warm_trainer.ingest(users[:warm_count], items[:warm_count], ratings[:warm_count])
    warm_seconds = time.perf_counter() - warm_started
    warm_trainer.close()

    rates: list[float] = []
    trial_details: list[dict[str, Any]] = []
    for trial in range(trials):
        trainer = FastPMFTrainer(config)
        started = time.perf_counter()
        report = trainer.ingest(users, items, ratings)
        elapsed = time.perf_counter() - started
        rate = records / elapsed
        rates.append(rate)
        objective = trainer.kernel.objective()
        trial_details.append(
            {
                "trial": trial + 1,
                "elapsed_seconds": elapsed,
                "rate_updates_per_second": rate,
                "report": report.to_dict(),
                "objective_total": objective[3],
            }
        )
        trainer.close()

    median_rate = statistics.median(rates)
    minimum_rate = min(rates)
    maximum_rate = max(rates)
    threshold = 500_000.0
    return {
        "engine": "pmf_training.fast.FastPMFTrainer",
        "path": "c11 batch with UTF-8 identity map, pair deduplication, versions, and PMF SGD",
        "workload": {
            "records": records,
            "active_users_capacity": entities,
            "active_items_capacity": entities,
            "rank": rank,
            "unique_pairs_per_trial": records,
            "duplicates_in_workload": 0,
        },
        "warmup": {
            "records": warm_count,
            "elapsed_seconds": warm_seconds,
            "rate_updates_per_second": warm_count / warm_seconds,
            "report": warm_report.to_dict(),
        },
        "trials": trial_details,
        "rates_updates_per_second": rates,
        "median_rate": median_rate,
        "minimum_rate": minimum_rate,
        "maximum_rate": maximum_rate,
        "threshold_updates_per_second": threshold,
        "median_gate_passed": median_rate >= threshold,
        "minimum_gate_passed": minimum_rate >= threshold,
        "stable_gate_passed": median_rate >= threshold and sum(rate >= threshold for rate in rates) >= max(1, trials - 1),
    }


def benchmark_event_api(records: int, rank: int) -> dict[str, Any]:
    config = PMFConfig(rank=rank, emit_regularization=False)
    trainer = PMFTrainer(config)
    started = time.perf_counter()
    for index in range(records):
        user = index % 20_000
        item = (index * 131) % 30_000
        trainer.apply_rating((f"u{user}", f"i{item}", 1.0 + (index % 5)))
    elapsed = time.perf_counter() - started
    counts = trainer.counts
    trainer.close()
    return {
        "engine": "pmf_training.PMFTrainer",
        "path": "single-record versioned Python/ctypes event API",
        "records": records,
        "elapsed_seconds": elapsed,
        "rate_updates_per_second": records / elapsed,
        "counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark PMF rating update throughput")
    parser.add_argument("--records", type=int, default=500_000)
    parser.add_argument("--entities", type=int, default=100_000)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--event-records", type=int, default=100_000)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "schema": "pmf-benchmark/1",
        "generated_at_unix": time.time(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cpu_model": cpu_model_name(),
            "loadavg": list(os.getloadavg()),
        },
        "thresholds": {"rating_updates_per_second": 500_000},
        "native_batch": benchmark_fast(
            args.records, args.entities, args.rank, args.trials, args.warmup, args.seed
        ),
        "event_api_reference": benchmark_event_api(args.event_records, args.rank),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    native = report["native_batch"]
    print(json.dumps({
        "output": str(output),
        "median_rate": native["median_rate"],
        "minimum_rate": native["minimum_rate"],
        "median_gate_passed": native["median_gate_passed"],
        "stable_gate_passed": native["stable_gate_passed"],
        "event_api_rate": report["event_api_reference"]["rate_updates_per_second"],
    }, ensure_ascii=False, indent=2))
    return 0 if native["stable_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
