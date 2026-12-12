"""Reproducible acceptance checks for the GMM responsibility deliverable."""

from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path

from gmm_responsibility import (
    compute_responsibilities,
    compute_shards,
    run_em_shards,
    update_model,
)
from gmm_responsibility.reference import decimal_responsibilities

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "verification"
TOLERANCE = 1e-6


def max_abs_error(left, right) -> float:
    if isinstance(right, (list, tuple)):
        return max(
            (max_abs_error(a, b) for a, b in zip(left, right)),
            default=0.0,
        )
    return abs(float(left) - float(right))


def tiny_variance_check() -> dict:
    components = [
        {
            "id": "wide",
            "weight": 0.4,
            "mean": [0.0, 0.0],
            "covariance": [1.0, 0.1, 0.1, 0.5],
        },
        {
            "id": "tiny",
            "weight": 0.6,
            "mean": [1e-150, 0.0],
            "variance": 1e-300,
        },
    ]
    samples = [
        {"id": "s0", "x": [0.5e-150, 0.0]},
        {"id": "s1", "x": [0.0, 1.0]},
        {"id": "s2", "x": [0.5e-150, 0.0]},
    ]
    reference = decimal_responsibilities(samples, components)
    errors: dict[str, float] = {}
    for backend in ("native", "python"):
        result = compute_responsibilities(samples, components, backend=backend)
        error = max_abs_error(result.responsibilities.tolist(), reference["responsibilities"])
        error = max(error, max_abs_error([c.stats.n for c in result.components], reference["stats_n"]))
        error = max(
            error,
            max_abs_error(
                [c.stats.sum_x for c in result.components],
                reference["stats_sum_x"],
            ),
        )
        error = max(
            error,
            max_abs_error(
                [c.stats.sum_xx for c in result.components],
                reference["stats_sum_xx"],
            ),
        )
        errors[backend] = error
    smallest = min(
        value
        for row in compute_responsibilities(samples, components, backend="native").responsibilities
        for value in row
        if value > 0.0
    )
    return {
        "name": "tiny_variance_high_precision",
        "passed": max(errors.values()) < TOLERANCE and smallest > 0.0,
        "max_abs_error": max(errors.values()),
        "per_backend_max_abs_error": errors,
        "smallest_positive_responsibility": smallest,
        "responsibility_truncated": smallest == 0.0,
    }


def shard_reorder_check() -> dict:
    components = [
        {"id": "c0", "weight": 0.3, "mean": [-1.0], "variance": 0.7},
        {"id": "c1", "weight": 0.3, "mean": [0.5], "variance": 0.2},
        {"id": "c2", "weight": 0.4, "mean": [2.0], "variance": 1.5},
    ]
    samples = [
        {"id": f"s{index:03d}", "x": [((index * 37) % 17 - 8) / 3.0]}
        for index in range(48)
    ]
    expected = compute_responsibilities(samples, components, backend="native")
    expected_rows = {
        sample_id: expected.responsibilities[index]
        for index, sample_id in enumerate(expected.sample_ids)
    }
    expected_assignments = dict(zip(expected.sample_ids, expected.assignment_ids))
    shards = [
        {"id": "a", "samples": samples[:11]},
        {"id": "b", "samples": samples[11:29]},
        {"id": "c", "samples": samples[29:41]},
        {"id": "d", "samples": samples[41:]},
    ]
    randomizer = random.Random(20261212)
    worst_error = 0.0
    mapping_stable = True
    for _attempt in range(32):
        randomizer.shuffle(shards)
        merged = compute_shards(shards, components, backend="native")
        for index, sample_id in enumerate(merged.sample_ids):
            worst_error = max(
                worst_error,
                max_abs_error(merged.responsibilities[index], expected_rows[sample_id]),
            )
            mapping_stable = mapping_stable and (
                merged.assignment_ids[index] == expected_assignments[sample_id]
            )
    return {
        "name": "shard_reorder",
        "passed": mapping_stable and worst_error < TOLERANCE,
        "permutations": 32,
        "max_abs_error": worst_error,
        "sample_to_component_mapping_stable": mapping_stable,
    }


def empty_recovery_check() -> dict:
    model = [
        {"id": "active", "weight": 1.0 - 1e-9, "mean": [0.0], "variance": 1.0},
        {"id": "empty", "weight": 1e-9, "mean": [100.0], "variance": 1e-300},
    ]
    first = compute_responsibilities([{"id": "old", "x": [0.0]}], model, backend="native")
    updated = update_model(model, first)
    recovered = compute_responsibilities(
        [{"id": "new", "x": [100.0]}], updated, backend="native"
    )
    empty_first = first.components[1]
    recovered_component = recovered.components[1]
    passed = (
        empty_first.empty
        and empty_first.stats.n == 0.0
        and recovered_component.stats.n == 1.0
        and abs(recovered_component.stats.sum_x[0] - 100.0) < TOLERANCE
        and recovered.assignments == [1]
    )
    return {
        "name": "empty_component_recovery",
        "passed": passed,
        "empty_round_stats_n": empty_first.stats.n,
        "recovered_round_stats_n": recovered_component.stats.n,
        "recovered_round_sum_x": recovered_component.stats.sum_x,
        "old_statistics_reused": recovered_component.stats.sum_x != [100.0],
    }


def distributed_em_check() -> dict:
    components = [
        {"id": "left", "weight": 0.5, "mean": [-1.0], "variance": 1.0},
        {"id": "right", "weight": 0.5, "mean": [1.0], "variance": 1.0},
    ]
    samples = [
        {"id": f"s{index:02d}", "x": [((index % 7) - 3) / 2.0]}
        for index in range(20)
    ]
    shards = [
        {"id": "w0", "samples": samples[:5]},
        {"id": "w1", "samples": samples[5:12]},
        {"id": "w2", "samples": samples[12:17]},
        {"id": "w3", "samples": samples[17:]},
    ]
    expected = run_em_shards(shards, components, iterations=4, backend="native")
    randomizer = random.Random(99)
    worst_error = 0.0
    mapping_stable = True
    for _attempt in range(12):
        randomizer.shuffle(shards)
        actual = run_em_shards(shards, components, iterations=4, backend="native")
        worst_error = max(
            worst_error,
            max_abs_error(
                actual.final_estep.responsibilities.tolist(),
                expected.final_estep.responsibilities.tolist(),
            ),
        )
        mapping_stable = mapping_stable and (
            actual.final_estep.assignment_ids
            == expected.final_estep.assignment_ids
        )
        for left, right in zip(actual.final_model, expected.final_model):
            mapping_stable = mapping_stable and left.id == right.id
            worst_error = max(worst_error, max_abs_error(left.mean, right.mean))
            worst_error = max(
                worst_error,
                max_abs_error(left.covariance, right.covariance),
            )
    return {
        "name": "distributed_em_reorder",
        "passed": mapping_stable and worst_error < TOLERANCE,
        "permutations": 12,
        "iterations": 4,
        "max_abs_error": worst_error,
        "component_identity_and_mapping_stable": mapping_stable,
    }


def performance_check() -> dict:
    binary = ROOT / "build" / "gmm_bench"
    if not binary.is_file():
        return {
            "name": "throughput_and_scratch",
            "passed": False,
            "error": "build/gmm_bench is missing; run make first",
        }
    completed = subprocess.run(
        [str(binary), "--samples", "1000000", "--components", "4", "--dim", "1"],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    passed = (
        report["pairs_per_second"] >= 1_000_000.0
        and report["scratch_ratio"] < 0.20
    )
    return {
        "name": "throughput_and_scratch",
        "passed": passed,
        **report,
    }


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    checks = [
        tiny_variance_check(),
        shard_reorder_check(),
        empty_recovery_check(),
        distributed_em_check(),
        performance_check(),
    ]
    passed = all(check["passed"] for check in checks)
    report = {
        "schema": "gmm-acceptance-v1",
        "passed": passed,
        "tolerance": TOLERANCE,
        "checks": checks,
    }
    (REPORT_DIR / "acceptance-report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
