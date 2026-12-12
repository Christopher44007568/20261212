"""Benchmark for the direction audit contract.

The timed library path includes normalization, exact bucket updates, circular
vector statistics, and the one-pass circular boundary scan.  The rotated
workload also includes construction of the rotated input.  The CLI measurement
includes Python startup, JSON parsing, auditing and report writing.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from direction_audit import DirectionAuditor, audit_directions  # noqa: E402


ANGLE_COUNT = 1_000_000
TARGET_THROUGHPUT = 800_000.0


def unique_real_directions(n: int) -> list[float]:
    return [(i * 360.0 / n) % 360.0 for i in range(n)]


def repeated_bucket_directions(n: int, bucket_count: int) -> list[float]:
    quotient, remainder = divmod(n, bucket_count)
    angles: list[float] = []
    for index in range(bucket_count):
        direction = index * 360.0 / bucket_count
        count = quotient + (1 if index < remainder else 0)
        angles.extend([direction] * count)
    return angles


def cross_zero_sector(n: int, bucket_count: int = 26) -> list[float]:
    offsets = [-10.0 + 20.0 * index / (bucket_count - 1) for index in range(bucket_count)]
    directions = [offset % 360.0 for offset in offsets]
    quotient, remainder = divmod(n, bucket_count)
    angles: list[float] = []
    for index, direction in enumerate(directions):
        count = quotient + (1 if index < remainder else 0)
        angles.extend([direction] * count)
    return angles


def _run_timed(angles: list[float], repeats: int) -> dict:
    elapsed_runs: list[float] = []
    throughput_runs: list[float] = []
    report = None
    for _ in range(repeats):
        started = time.perf_counter()
        report = audit_directions(angles)
        elapsed = time.perf_counter() - started
        elapsed_runs.append(elapsed)
        throughput_runs.append(len(angles) / elapsed)

    assert report is not None
    return {
        "angles": len(angles),
        "valid_angle_count": report["valid_angle_count"],
        "distinct_bucket_count": report["bucket_count"],
        "elapsed_seconds_median": statistics.median(elapsed_runs),
        "elapsed_seconds_min": min(elapsed_runs),
        "elapsed_seconds_max": max(elapsed_runs),
        "throughput_angles_per_second_median": statistics.median(throughput_runs),
        "throughput_angles_per_second_min_run": min(throughput_runs),
        "throughput_angles_per_second_max_run": max(throughput_runs),
        "runs": repeats,
    }


def _run_rotated_timed(base_angles: list[float], rotation: float, repeats: int) -> dict:
    elapsed_runs: list[float] = []
    throughput_runs: list[float] = []
    report = None
    for _ in range(repeats):
        started = time.perf_counter()
        rotated = [(angle + rotation) % 360.0 for angle in base_angles]
        report = audit_directions(rotated)
        elapsed = time.perf_counter() - started
        elapsed_runs.append(elapsed)
        throughput_runs.append(len(base_angles) / elapsed)

    assert report is not None
    return {
        "angles": len(base_angles),
        "rotation_degrees": rotation,
        "valid_angle_count": report["valid_angle_count"],
        "distinct_bucket_count": report["bucket_count"],
        "elapsed_seconds_median": statistics.median(elapsed_runs),
        "elapsed_seconds_min": min(elapsed_runs),
        "elapsed_seconds_max": max(elapsed_runs),
        "throughput_angles_per_second_median": statistics.median(throughput_runs),
        "throughput_angles_per_second_min_run": min(throughput_runs),
        "throughput_angles_per_second_max_run": max(throughput_runs),
        "runs": repeats,
        "includes_rotation_construction": True,
    }


def _state_growth(angles: list[float]) -> dict:
    auditor = DirectionAuditor()
    auditor.add_many(angles)
    dict_table_bytes = sys.getsizeof(auditor.buckets)
    key_object_bytes = sum(sys.getsizeof(direction) for direction in auditor.buckets)
    return {
        "observed_angle_count": auditor.valid_angle_count,
        "bucket_count": len(auditor.buckets),
        "dict_table_bytes": dict_table_bytes,
        "key_object_bytes": key_object_bytes,
        "estimated_direction_state_bytes": dict_table_bytes + key_object_bytes,
    }


def _shard_merge(angles: list[float], shard_count: int) -> dict:
    shards: list[DirectionAuditor] = []
    for index in range(shard_count):
        start = index * len(angles) // shard_count
        end = (index + 1) * len(angles) // shard_count
        shard = DirectionAuditor()
        shard.add_many(angles[start:end])
        shards.append(shard)

    merged = DirectionAuditor()
    started = time.perf_counter()
    for shard in shards:
        merged.merge(shard)
    elapsed = time.perf_counter() - started

    assert merged.bucket_count == len(set(angles)) or len(merged.buckets) == ANGLE_COUNT
    assert merged.valid_angle_count == len(angles)
    return {
        "shard_count": shard_count,
        "merged_bucket_count": merged.bucket_count,
        "merged_valid_count": merged.valid_angle_count,
        "merge_elapsed_seconds": elapsed,
    }


def _cli_end_to_end(angles: list[float]) -> dict:
    with tempfile.TemporaryDirectory(prefix="direction-audit-") as directory:
        input_path = Path(directory) / "angles.json"
        output_path = Path(directory) / "report.json"
        with input_path.open("w", encoding="utf-8") as handle:
            json.dump(angles, handle, separators=(",", ":"))

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        started = time.perf_counter()
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "direction_audit",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
            ],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        elapsed = time.perf_counter() - started

        if process.returncode != 0:
            raise RuntimeError(f"CLI benchmark failed: {process.stderr}")
        report = json.loads(output_path.read_text(encoding="utf-8"))
        passed = (
            process.returncode == 0
            and report.get("valid_angle_count") == len(angles)
            and report.get("bucket_count") == len(angles)
        )
        return {
            "angles": len(angles),
            "returncode": process.returncode,
            "elapsed_seconds": elapsed,
            "throughput_angles_per_second": len(angles) / elapsed,
            "valid_angle_count": report.get("valid_angle_count"),
            "distinct_bucket_count": report.get("bucket_count"),
            "passed": passed,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-report.json"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    print(f"Generating {ANGLE_COUNT:,} angles per workload...")
    unique_angles = unique_real_directions(ANGLE_COUNT)
    repeated_angles = repeated_bucket_directions(ANGLE_COUNT, 250_000)
    sector_angles = cross_zero_sector(ANGLE_COUNT)

    workloads = {
        "unique_real_directions": _run_timed(unique_angles, args.repeats),
        "250k_repeated_buckets": _run_timed(repeated_angles, args.repeats),
        "cross_zero_weighted_sector": _run_timed(sector_angles, args.repeats),
        "rotated_cross_zero_including_rotation": _run_rotated_timed(
            sector_angles, 352.5, args.repeats
        ),
    }

    state_growth = _state_growth(unique_angles)
    shard_merge = _shard_merge(unique_angles, 8)
    cli = _cli_end_to_end(unique_angles)

    throughput_gate = all(
        workload["throughput_angles_per_second_median"] >= TARGET_THROUGHPUT
        for workload in workloads.values()
    )
    cli_gate = cli["passed"] and cli["throughput_angles_per_second"] >= TARGET_THROUGHPUT
    passed = throughput_gate and cli_gate

    report = {
        "schema_version": "direction-audit-benchmark/1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "parameters": {
            "n": ANGLE_COUNT,
            "repeats": args.repeats,
            "min_throughput": TARGET_THROUGHPUT,
        },
        "workloads": workloads,
        "state_growth": state_growth,
        "shard_merge": shard_merge,
        "cli_end_to_end": cli,
        "throughput_gate_passed": throughput_gate,
        "cli_gate_passed": cli_gate,
        "passed": passed,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, workload in workloads.items():
        status = "PASS" if workload["throughput_angles_per_second_median"] >= TARGET_THROUGHPUT else "FAIL"
        print(
            f"{name}: median {workload['throughput_angles_per_second_median']:,.0f} "
            f"angles/s, worst run {workload['throughput_angles_per_second_min_run']:,.0f}, "
            f"buckets {workload['distinct_bucket_count']:,}, {status}"
        )
    print(
        "State growth: "
        f"{state_growth['bucket_count']:,} buckets, "
        f"dict table {state_growth['dict_table_bytes']:,} bytes, "
        f"keys {state_growth['key_object_bytes']:,} bytes"
    )
    print(
        "Shard merge: "
        f"{shard_merge['merged_bucket_count']:,} buckets in "
        f"{shard_merge['merge_elapsed_seconds']:.4f}s"
    )
    print(
        "CLI JSON end-to-end: "
        f"{cli['throughput_angles_per_second']:,.0f} angles/s "
        f"({cli['elapsed_seconds']:.3f}s), passed={cli['passed']}"
    )
    print(f"Wrote {output_path}")
    print(f"Gates: throughput={throughput_gate}, cli={cli_gate}, passed={passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
