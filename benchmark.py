#!/usr/bin/env python3
"""Throughput and state-growth benchmark for paired binary audit."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

from paired_binary_audit.core import analyze_long_events
from paired_binary_audit.native import native_available

ROOT = Path(__file__).resolve().parent


def generate_events(pair_count: int, seed: int = 50064) -> list[tuple[str, int, int]]:
    rng = random.Random(seed)
    events: list[tuple[str, int, int]] = []
    for index in range(pair_count):
        identity = f"user-{index:09d}"
        events.append((identity, 0, rng.randrange(2)))
        events.append((identity, 1, rng.randrange(2)))
    rng.shuffle(events)
    return events


def time_backend(events: list[tuple[str, int, int]], backend: str, runs: int, warmup: int) -> dict[str, Any]:
    pair_count = len(events) // 2
    for _ in range(warmup):
        analyze_long_events(events, backend=backend)

    durations: list[float] = []
    report = None
    for _ in range(runs):
        started = time.perf_counter()
        report = analyze_long_events(events, backend=backend)
        elapsed = time.perf_counter() - started
        durations.append(elapsed)

    median_seconds = statistics.median(durations)
    return {
        "backend": backend,
        "pair_count": pair_count,
        "event_count": len(events),
        "runs": runs,
        "warmup": warmup,
        "durations_seconds": durations,
        "median_seconds": median_seconds,
        "median_pairs_per_second": pair_count / median_seconds,
        "median_events_per_second": len(events) / median_seconds,
        "valid_pairs": report["valid_pairs"] if report else None,
        "identity_state_entries": report["counts"]["identity_count"] if report else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=1_000_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--backend", choices=("native", "python", "both"), default="both")
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    parser.add_argument("--gate-pairs-per-second", type=float, default=1_000_000)
    parser.add_argument("--strict-binding-gate", action="store_true",
                        help="fail when the ctypes/Python binding path is below the gate")
    args = parser.parse_args()

    events = generate_events(args.pairs)
    backends = ["native", "python"] if args.backend == "both" else [args.backend]
    results = []
    for backend in backends:
        if backend == "native" and not native_available():
            results.append({"backend": "native", "available": False})
            continue
        results.append(time_backend(events, backend, args.runs, args.warmup))

    native_result = next((item for item in results if item.get("backend") == "native"), None)
    gate_passed = bool(
        native_result
        and native_result.get("median_pairs_per_second", 0) >= args.gate_pairs_per_second
    )
    payload = {
        "schema": "paired-binary-audit-benchmark/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {"logical_cpus": os_cpu_count()},
        "gate_pairs_per_second": args.gate_pairs_per_second,
        "native_gate_passed": gate_passed,
        "results": results,
        "measurement_scope": (
            "Each pair is one stable identity with two canonical side events. "
            "The timed public call includes shuffled event handling, identity "
            "dictionary/c++ map verification, duplicate masks, tally construction, "
            "and Tango interval calculation."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for result in results:
        if result.get("available") is False:
            print("native backend unavailable")
            continue
        print(
            f"{result['backend']}: median {result['median_pairs_per_second']:,.0f} pairs/s "
            f"({result['median_events_per_second']:,.0f} events/s), "
            f"median {result['median_seconds']:.3f}s for {result['pair_count']:,} pairs"
        )
    if native_result is not None:
        print(f"native binding gate >= {args.gate_pairs_per_second:,.0f} pairs/s: "
              f"{'PASS' if gate_passed else 'FAIL'}")
    else:
        print("native binding benchmark skipped for --backend python")
    print(f"report: {output_path}")
    if args.strict_binding_gate and not gate_passed and args.backend != "python":
        return 1
    return 0


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 0


if __name__ == "__main__":
    raise SystemExit(main())
