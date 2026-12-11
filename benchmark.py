#!/usr/bin/env python3
"""Measure run-audit throughput and verify chunk/reference equivalence.

The timed path is ``audit_split``. It includes representation normalization,
chunk slicing, every inter-chunk boundary check, and the final tail flush.
"""

from __future__ import annotations

import json
import platform
import random
import sys
import time
from pathlib import Path

from run_audit import RunAuditor, audit_split, reference_audit

ROOT = Path(__file__).resolve().parent
DEFAULT_BITS = 10_000_000
DEFAULT_CHUNK_SIZE = 4096
DEFAULT_REPEATS = 5
THROUGHPUT_GATE_BITS_PER_SECOND = 5_000_000

SEGMENT_FIELDS = (
    "valid_bit_count",
    "run_count",
    "zero_count",
    "one_count",
    "first_run",
    "last_run",
    "longest_run",
    "longest_run_tie_count",
    "anomaly_positions",
    "randomness",
    "audit_verdict",
)


def deterministic_bits(count: int, seed: int = 20261212) -> str:
    rng = random.Random(seed)
    return format(rng.getrandbits(count), f"0{count}b")


def segment_signature(result: object) -> tuple[object, ...]:
    return tuple(getattr(result, field) for field in SEGMENT_FIELDS)


def verify_chunk_equivalence() -> dict[str, object]:
    sequence = deterministic_bits(200_000, seed=20261212)
    sequence = sequence[:40_000] + "0" * 96 + sequence[40_000:]
    expected = reference_audit(sequence)
    actual = audit_split(sequence, 4096)
    if segment_signature(actual) != segment_signature(expected):
        raise AssertionError("chunked benchmark fixture differs from exact reference")

    probe = RunAuditor(long_run_alpha=None)
    probe.feed(b"01" * 10_000)
    probe.finish()
    return {
        "verified_bits": len(sequence),
        "longest_run_start": actual.longest_run.start if actual.longest_run else None,
        "longest_run_length": actual.longest_run.length if actual.longest_run else None,
        "auditor_dict_bytes_after_10000_events": sys.getsizeof(probe.__dict__),
        "scanner_working_state": "O(1) current run plus aggregate counters",
    }


def run_benchmark() -> dict[str, object]:
    bit_count = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BITS
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CHUNK_SIZE
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_REPEATS

    equivalence = verify_chunk_equivalence()
    sequence = deterministic_bits(bit_count)
    chunk_count = (bit_count + chunk_size - 1) // chunk_size

    # Warm one full pass so first-call allocation and branch prediction do not
    # dominate the reported steady-state measurements.
    warm = audit_split(sequence, chunk_size)
    if warm.valid_bit_count != bit_count:
        raise AssertionError("benchmark sequence bit count changed")

    times_seconds: list[float] = []
    result = warm
    for _ in range(repeats):
        started = time.perf_counter()
        result = audit_split(sequence, chunk_size)
        elapsed = time.perf_counter() - started
        times_seconds.append(elapsed)

    rates = [bit_count / elapsed for elapsed in times_seconds]
    sorted_times = sorted(times_seconds)
    median_seconds = sorted_times[len(sorted_times) // 2]
    median_rate = bit_count / median_seconds
    minimum_rate = min(rates)

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "bit_count": bit_count,
        "chunk_size": chunk_size,
        "chunk_count": chunk_count,
        "repeats": repeats,
        "timed_scope": (
            "audit_split including string normalization, chunk slicing, "
            "boundary checks, and tail flush"
        ),
        "times_seconds": times_seconds,
        "rates_bits_per_second": rates,
        "median_seconds": median_seconds,
        "median_bits_per_second": median_rate,
        "minimum_run_bits_per_second": minimum_rate,
        "gate_bits_per_second": THROUGHPUT_GATE_BITS_PER_SECOND,
        "throughput_gate_passed": median_rate >= THROUGHPUT_GATE_BITS_PER_SECOND,
        "chunk_cost_accounting": {
            "boundary_checks": result.chunk_status.boundary_checks,
            "boundary_same_bit": result.chunk_status.boundary_same_bit,
            "boundary_changed_bit": result.chunk_status.boundary_changed_bit,
            "tail_chunk_size": result.chunk_status.last_chunk_size,
            "tail_flushes": result.chunk_status.tail_flushes,
            "state_resets": result.chunk_status.state_resets,
        },
        "result_summary": result.to_dict(),
        "correctness": equivalence,
    }
    return report


def main() -> int:
    report = run_benchmark()
    output_path = ROOT / "benchmark-report.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print(f"bits={report['bit_count']} chunks={report['chunk_count']}")
    print(
        "median throughput = "
        f"{report['median_bits_per_second'] / 1_000_000:.2f} Mbit/s"
    )
    print(
        "minimum observed run = "
        f"{report['minimum_run_bits_per_second'] / 1_000_000:.2f} Mbit/s"
    )
    print(f"gate >= 5.00 Mbit/s: {report['throughput_gate_passed']}")
    print(f"report written to {output_path}")
    return 0 if report["throughput_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
