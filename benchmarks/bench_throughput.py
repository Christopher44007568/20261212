#!/usr/bin/env python3
"""Throughput and accounting benchmark for the concordance audit."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from concordance_audit import audit_records, iter_comparable_pairs  # noqa: E402
from concordance_audit.io import write_jsonl  # noqa: E402
from concordance_audit.model import Record  # noqa: E402


def generate_cohort(
    samples: int,
    seed: int,
    censoring_rate: float,
    time_points: int,
    tied_score_rate: float,
) -> list[Record]:
    rng = random.Random(seed)
    records: list[Record] = []
    tie_scores = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    for index in range(samples):
        time = float(rng.randint(1, time_points))
        event = rng.random() >= censoring_rate
        if rng.random() < tied_score_rate:
            score = float(rng.choice(tie_scores))
        else:
            score = round(rng.gauss(0.0, 1.0), 6)
        records.append(
            Record(
                identity=f"bench-{seed}-{index:06d}",
                time=time,
                event=event,
                score=score,
            )
        )
    return records


def median_rate(pair_count: int, seconds: float) -> float:
    return pair_count / seconds if seconds > 0 else 0.0


def benchmark_inprocess(records: list[Record], rounds: int) -> dict:
    warm_report = audit_records(records, compute_interval=False)
    assert warm_report["pair_accounting_reconciled"]

    seconds_list: list[float] = []
    report = warm_report
    tracemalloc.start()
    try:
        for _ in range(rounds):
            started = time.perf_counter()
            report = audit_records(records, compute_interval=False)
            seconds_list.append(time.perf_counter() - started)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    median_seconds = statistics.median(seconds_list)
    comparable = report["comparable_pairs"]
    total_pairs = report["total_pairs"]
    return {
        "round_seconds": seconds_list,
        "median_audit_seconds": median_seconds,
        "comparable_pairs": comparable,
        "total_pairs": total_pairs,
        "median_comparable_pairs_per_second": median_rate(comparable, median_seconds),
        "median_all_pairs_per_second": median_rate(total_pairs, median_seconds),
        "median_records_per_second": median_rate(len(records), median_seconds),
        "tracemalloc_peak_bytes": peak_bytes,
        "distinct_time_points": report["distinct_time_points"],
        "active_risk_time_points": report["active_risk_time_points"],
        "report": report,
    }


def benchmark_pair_stream(records: list[Record], rounds: int) -> dict:
    seconds_list: list[float] = []
    count = 0
    for _ in range(rounds):
        started = time.perf_counter()
        count = sum(1 for _ in iter_comparable_pairs(records))
        seconds_list.append(time.perf_counter() - started)
    median_seconds = statistics.median(seconds_list)

    with tempfile.NamedTemporaryFile(prefix="conc-pair-stream-", suffix=".jsonl", delete=False) as temporary:
        stream_path = Path(temporary.name)
    jsonl_seconds = None
    jsonl_count = 0
    try:
        started = time.perf_counter()
        jsonl_count = write_jsonl(
            stream_path,
            (pair.to_dict() for pair in iter_comparable_pairs(records)),
        )
        jsonl_seconds = time.perf_counter() - started
    finally:
        stream_path.unlink(missing_ok=True)

    return {
        "round_seconds": seconds_list,
        "median_stream_seconds": median_seconds,
        "pair_count": count,
        "median_pairs_per_second": median_rate(count, median_seconds),
        "jsonl_write_seconds": jsonl_seconds,
        "jsonl_pair_count": jsonl_count,
        "jsonl_pairs_per_second": median_rate(jsonl_count, jsonl_seconds or 0.0),
    }


def benchmark_cli(records: list[Record], rounds: int) -> dict:
    with tempfile.NamedTemporaryFile(prefix="conc-bench-cohort-", suffix=".jsonl", delete=False) as temporary:
        input_path = Path(temporary.name)
    try:
        write_jsonl(
            input_path,
            (
                {
                    "id": record.identity,
                    "time": record.time,
                    "event": record.event,
                    "score": record.score,
                }
                for record in records
            ),
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        seconds_list: list[float] = []
        report: dict | None = None
        for _ in range(rounds):
            started = time.perf_counter()
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "concordance_audit",
                    str(input_path),
                    "--no-ci",
                    "--compact",
                ],
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            elapsed = time.perf_counter() - started
            if process.returncode != 0:
                raise RuntimeError(f"CLI benchmark failed: {process.stderr}")
            report = json.loads(process.stdout)
            seconds_list.append(elapsed)
        median_seconds = statistics.median(seconds_list)
        assert report is not None
        return {
            "round_seconds": seconds_list,
            "median_cli_seconds": median_seconds,
            "comparable_pairs": report["comparable_pairs"],
            "median_cli_pairs_per_second": median_rate(
                report["comparable_pairs"], median_seconds
            ),
        }
    finally:
        input_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--censoring-rate", type=float, default=0.32)
    parser.add_argument("--time-points", type=int, default=256)
    parser.add_argument("--tied-score-rate", type=float, default=0.18)
    parser.add_argument("--stream-samples", type=int, default=2048)
    parser.add_argument("--stream-rounds", type=int, default=1)
    parser.add_argument("--cli-rounds", type=int, default=1)
    parser.add_argument("--min-pairs-per-second", type=float, default=1_000_000.0)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    args = parser.parse_args()

    records = generate_cohort(
        args.samples,
        args.seed,
        args.censoring_rate,
        args.time_points,
        args.tied_score_rate,
    )
    stream_records = generate_cohort(
        args.stream_samples,
        args.seed + 1,
        args.censoring_rate,
        args.time_points,
        args.tied_score_rate,
    )

    print(f"main cohort: samples={args.samples} rounds={args.rounds}", flush=True)
    inprocess = benchmark_inprocess(records, args.rounds)
    correctness_report = inprocess.pop("report")
    print(
        f"aggregate median={inprocess['median_audit_seconds']:.6f}s "
        f"C={inprocess['comparable_pairs']} "
        f"pairs/s={inprocess['median_comparable_pairs_per_second']:,.0f}",
        flush=True,
    )

    print(f"pair stream cohort: samples={args.stream_samples}", flush=True)
    stream = benchmark_pair_stream(stream_records, args.stream_rounds)
    print(
        f"stream median={stream['median_stream_seconds']:.6f}s "
        f"C={stream['pair_count']} pairs/s={stream['median_pairs_per_second']:,.0f}",
        flush=True,
    )

    print("CLI end-to-end", flush=True)
    cli = benchmark_cli(records, args.cli_rounds)
    print(
        f"cli median={cli['median_cli_seconds']:.6f}s "
        f"pairs/s={cli['median_cli_pairs_per_second']:,.0f}",
        flush=True,
    )

    fast_passed = inprocess["median_comparable_pairs_per_second"] >= args.min_pairs_per_second
    stream_passed = stream["median_pairs_per_second"] >= args.min_pairs_per_second
    cli_passed = cli["median_cli_pairs_per_second"] >= args.min_pairs_per_second
    accounting_passed = bool(correctness_report["pair_accounting_reconciled"])
    counts_match = stream["jsonl_pair_count"] == stream["pair_count"]

    report = {
        "tool": "concordance-audit-benchmark",
        "schema": "concordance-audit-benchmark/1",
        "config": {
            "samples": args.samples,
            "rounds": args.rounds,
            "seed": args.seed,
            "censoring_rate": args.censoring_rate,
            "time_points": args.time_points,
            "tied_score_rate": args.tied_score_rate,
            "stream_samples": args.stream_samples,
            "stream_rounds": args.stream_rounds,
            "cli_rounds": args.cli_rounds,
        },
        "correctness": {
            "status": "ok" if accounting_passed and counts_match else "failed",
            "comparable_pairs": correctness_report["comparable_pairs"],
            "concordant_pairs": correctness_report["concordant_pairs"],
            "discordant_pairs": correctness_report["discordant_pairs"],
            "tied_score_pairs": correctness_report["tied_score_pairs"],
            "tied_time_pairs": correctness_report["tied_time_pairs"],
            "index": correctness_report["index"],
            "index_high_precision": correctness_report["index_high_precision"],
            "pair_accounting_reconciled": accounting_passed,
            "pair_stream_count": stream["pair_count"],
            "pair_stream_jsonl_count": stream["jsonl_pair_count"],
            "pair_stream_counts_match": counts_match,
        },
        "performance": {
            **inprocess,
            "pair_stream": stream,
            "cli": cli,
            "min_pairs_per_second": args.min_pairs_per_second,
        },
        "gate": {
            "min_pairs_per_second": args.min_pairs_per_second,
            "fast_aggregate_passed": fast_passed,
            "pair_stream_passed": stream_passed,
            "cli_passed": cli_passed,
            "pair_accounting_reconciled": accounting_passed,
            "pair_stream_counts_match": counts_match,
            "passed": fast_passed and stream_passed and cli_passed and accounting_passed and counts_match,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["performance"], ensure_ascii=False, indent=2))
    print("GATE", json.dumps(report["gate"], ensure_ascii=False))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
