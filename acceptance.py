#!/usr/bin/env python3
"""End-to-end acceptance for the multi-quantile regression loss component."""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from quantile_regression._env import ensure_external_site

ensure_external_site()

import numpy as np

from quantile_regression import (
    DIRECTION_ABOVE_TARGET,
    DIRECTION_BOUNDARY,
    DuplicateUpdateError,
    QuantileBatch,
    QuantileLossStream,
    central_high_precision_reference,
    load_checkpoint,
    quantile_loss_batch,
    quantile_loss_per_sample,
)
from quantile_regression.benchmark import run_benchmark

ARTIFACTS = ROOT / "artifacts"
ACCEPTANCE_DIR = ARTIFACTS / "acceptance"
ACCEPTANCE_DIR.mkdir(parents=True, exist_ok=True)

REPORT: dict[str, Any] = {
    "schema": "quantile-regression-acceptance-v1",
    "started_at": datetime.now(timezone.utc).isoformat(),
    "environment": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "working_directory": str(ROOT),
    },
    "checks": [],
    "metrics": {},
}
FAILURES: list[str] = []


def record_check(name: str, passed: bool, detail: str = "", **metrics: Any) -> None:
    entry = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "metrics": metrics,
    }
    REPORT["checks"].append(entry)
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
    if not passed:
        FAILURES.append(name)


def scenario(name: str, fn: Any) -> None:
    try:
        metrics = fn() or {}
        record_check(name, True, **metrics)
    except Exception as exc:  # noqa: BLE001 - report every acceptance failure
        detail = f"{type(exc).__name__}: {exc}"
        record_check(name, False, detail, traceback=traceback.format_exc())


def build_dataset():
    rng = np.random.default_rng(20261212)
    n = 128
    quantiles = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    targets = rng.normal(loc=0.0, scale=8.0, size=n)
    predictions = targets[:, None] + rng.normal(
        loc=0.0, scale=2.0, size=(n, quantiles.size)
    )
    predictions[0, :] = targets[0]
    predictions[1, 3] = targets[1]
    predictions[10, :] = targets[10] + 1e-12
    predictions[64, 2] = targets[64]
    predictions[-1, :] = targets[-1] + np.array(
        [
            0.0,
            1e-12,
            -1e-12,
            np.nextafter(0.0, 1.0),
            1e-10,
            -1e-10,
            0.0,
        ]
    )
    sample_ids = [f"acceptance-sample-{i:04d}" for i in range(n)]
    chunks = [(0, 32), (32, 63), (63, 96), (96, n)]
    return predictions, targets, quantiles, sample_ids, chunks


def check_hand_contract() -> dict[str, Any]:
    predictions = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    targets = np.array([1.0, 3.0, 3.0])
    quantiles = [0.1, 0.5]
    result = quantile_loss_batch(predictions, targets, quantiles)
    expected_loss = 1.1 / 6.0
    assert abs(result.loss - expected_loss) < 1e-15
    assert result.cell_count == 6
    assert result.update_ids.tolist() == [[0, 1], [2, 3], [4, 5]]
    assert result.direction_counts["boundary"] == 3
    return {"loss": result.loss, "cells": result.cell_count}


def check_high_precision_parity() -> dict[str, Any]:
    predictions, targets, quantiles, sample_ids, _ = build_dataset()
    fast = quantile_loss_batch(
        predictions, targets, quantiles, sample_ids=sample_ids
    )
    per_sample = quantile_loss_per_sample(
        predictions, targets, quantiles, sample_ids=sample_ids
    )
    oracle = central_high_precision_reference(
        predictions, targets, quantiles
    )

    term_error = float(np.max(np.abs(fast.loss_terms - oracle.loss_terms)))
    gradient_error = float(np.max(np.abs(fast.gradients - oracle.gradients)))
    loss_error = abs(fast.loss - oracle.loss)
    baseline_term_error = float(
        np.max(np.abs(fast.loss_terms - per_sample.loss_terms))
    )
    direction_mismatches = int(
        np.count_nonzero(fast.direction_states != per_sample.direction_states)
    )
    update_mismatches = int(
        np.count_nonzero(fast.update_ids != per_sample.update_ids)
    )

    assert loss_error < 1e-6, loss_error
    assert term_error < 1e-6, term_error
    assert gradient_error < 1e-6, gradient_error
    assert baseline_term_error == 0.0
    assert direction_mismatches == 0
    assert update_mismatches == 0

    with (ACCEPTANCE_DIR / "canonical-output.jsonl").open("w", encoding="utf-8") as handle:
        for record in fast.records():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "loss": fast.loss,
        "total_loss": fast.total_loss,
        "cell_count": fast.cell_count,
        "direction_counts": fast.direction_counts,
        "loss_by_quantile": fast.loss_by_quantile.tolist(),
        "max_decimal_loss_error": term_error,
        "max_decimal_gradient_error": gradient_error,
        "max_decimal_scalar_loss_error": loss_error,
    }
    (ACCEPTANCE_DIR / "canonical-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REPORT["metrics"]["canonical"] = summary
    return {
        "max_loss_error": loss_error,
        "max_term_error": term_error,
        "max_gradient_error": gradient_error,
        "direction_mismatches": direction_mismatches,
    }


def check_empty_and_duplicates() -> dict[str, Any]:
    empty = quantile_loss_batch([], [], [0.1, 0.5, 0.9])
    assert empty.cell_count == 0
    assert empty.loss == 0.0
    assert empty.update_ids.shape == (0, 3)

    targets = [0.37, 0.37, 0.37, 0.37]
    predictions = [[0.0], [0.5], [0.37], [0.37]]
    duplicated = quantile_loss_batch(
        predictions,
        targets,
        [0.5],
        sample_ids=["dup-0", "dup-1", "dup-2", "dup-3"],
    )
    np.testing.assert_allclose(
        duplicated.loss_terms.ravel(), [0.185, 0.065, 0.0, 0.0]
    )
    np.testing.assert_array_equal(duplicated.update_ids.ravel(), [0, 1, 2, 3])

    stream = QuantileLossStream()
    empty_outcome = stream.process_batch(
        QuantileBatch("empty-acceptance", [], [], [0.2, 0.8])
    )
    assert empty_outcome.new_cell_count == 0
    assert stream.next_update_id == 0
    return {"empty_cells": 0, "duplicate_target_rows": 4}


def check_boundary_policies_and_quantile_edges() -> dict[str, Any]:
    tie_expected = {"zero": 0.0, "left": -0.25, "right": 0.75}
    for policy, expected_gradient in tie_expected.items():
        tie_result = quantile_loss_batch(
            [[1.0]], [1.0], [0.25], boundary_policy=policy
        )
        assert tie_result.direction_states[0, 0] == DIRECTION_BOUNDARY
        assert tie_result.gradients[0, 0] == expected_gradient
        assert tie_result.loss_terms[0, 0] == 0.0

    predictions = np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 2.0]])
    targets = np.array([2.0, 1.0])
    quantiles = [0.0, 0.5, 1.0]
    result = quantile_loss_batch(predictions, targets, quantiles)
    reference = quantile_loss_per_sample(predictions, targets, quantiles)
    np.testing.assert_array_equal(result.direction_states, reference.direction_states)
    np.testing.assert_allclose(result.gradients, reference.gradients, atol=0.0)
    assert result.direction_states[0, 2] == DIRECTION_BOUNDARY
    assert result.direction_states[1, 1] == DIRECTION_BOUNDARY
    assert result.direction_states[1, 2] == DIRECTION_ABOVE_TARGET
    assert result.gradients[0, 0] == 0.0  # q=0 on a positive residual
    assert result.gradients[1, 2] == 0.0  # q=1 on a negative residual
    return {"policies": list(tie_expected), "edge_quantiles": [0.0, 0.5, 1.0]}


def check_checkpoint_recovery() -> dict[str, Any]:
    predictions, targets, quantiles, sample_ids, chunks = build_dataset()
    dataset = (predictions, targets, quantiles, sample_ids, chunks)

    def batch(index: int) -> QuantileBatch:
        start, stop = chunks[index]
        return QuantileBatch(
            batch_id=f"acceptance-chunk-{index}",
            predictions=predictions[start:stop],
            targets=targets[start:stop],
            quantiles=quantiles,
            sample_ids=sample_ids[start:stop],
        )

    checkpoint_dir = Path(
        tempfile.mkdtemp(prefix="quantile-checkpoint-", dir=ACCEPTANCE_DIR)
    )
    initial = QuantileLossStream(checkpoint_dir=checkpoint_dir)
    initial_outcomes = [initial.process_batch(batch(i)) for i in range(3)]
    checkpoint_file = checkpoint_dir / "quantile-regression-checkpoint.json"
    assert checkpoint_file.exists()

    recovered = load_checkpoint(checkpoint_file)
    replay_outcomes = [recovered.process_batch(batch(i)) for i in range(3)]
    assert all(outcome.replayed for outcome in replay_outcomes)

    tail = batch(3)
    lost_tail_attempt = quantile_loss_batch(
        tail.predictions,
        tail.targets,
        tail.quantiles,
        sample_ids=tail.sample_ids,
        start_update_id=recovered.next_update_id,
    )
    tail_outcome = recovered.process_batch(tail)
    assert not tail_outcome.replayed
    np.testing.assert_array_equal(
        tail_outcome.result.update_ids, lost_tail_attempt.update_ids
    )

    tail_replay = recovered.process_batch(tail)
    assert tail_replay.replayed
    assert tail_replay.new_cell_count == 0

    outcomes = replay_outcomes + [tail_outcome]
    joined_ids = np.concatenate(
        [outcome.result.update_ids for outcome in outcomes], axis=0
    )
    joined_directions = np.concatenate(
        [outcome.result.direction_states for outcome in outcomes], axis=0
    )
    joined_terms = np.concatenate(
        [outcome.result.loss_terms for outcome in outcomes], axis=0
    )
    joined_gradients = np.concatenate(
        [outcome.result.gradients for outcome in outcomes], axis=0
    )
    canonical = quantile_loss_batch(
        predictions, targets, quantiles, sample_ids=sample_ids
    )
    np.testing.assert_array_equal(joined_ids, canonical.update_ids)
    np.testing.assert_array_equal(joined_directions, canonical.direction_states)
    np.testing.assert_allclose(joined_terms, canonical.loss_terms, atol=1e-15)
    np.testing.assert_allclose(joined_gradients, canonical.gradients, atol=1e-15)
    assert len(set(joined_ids.reshape(-1).tolist())) == joined_ids.size

    with (ACCEPTANCE_DIR / "recovery-output.jsonl").open("w", encoding="utf-8") as handle:
        for outcome in outcomes:
            for record in outcome.result.records():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    reloaded = load_checkpoint(checkpoint_file)
    assert reloaded.next_update_id == canonical.cell_count
    assert len(reloaded.processed_keys) == canonical.cell_count
    assert abs(reloaded.loss_sum - canonical.total_loss) < 1e-10

    duplicate_stream = QuantileLossStream()
    duplicate_stream.process_batch(
        QuantileBatch("one", [[1.0]], [1.0], [0.5], sample_ids=["same"])
    )
    try:
        duplicate_stream.process_batch(
            QuantileBatch("two", [[2.0]], [1.0], [0.5], sample_ids=["same"])
        )
    except DuplicateUpdateError:
        duplicate_rejected = True
    else:
        raise AssertionError("duplicate sample-quantile update was accepted")

    REPORT["metrics"]["recovery"] = {
        "checkpoint_dir": str(checkpoint_dir),
        "total_cells": canonical.cell_count,
        "final_update_id": reloaded.next_update_id,
        "duplicate_identity_rejected": duplicate_rejected,
        "max_recovery_term_error": float(
            np.max(np.abs(joined_terms - canonical.loss_terms))
        ),
    }
    return {
        "total_cells": canonical.cell_count,
        "checkpoint": str(checkpoint_file),
        "duplicate_identity_rejected": duplicate_rejected,
    }


def check_performance_and_memory() -> dict[str, Any]:
    report = run_benchmark(
        samples=100_000,
        quantile_count=8,
        rounds=5,
        json_out=ARTIFACTS / "benchmark-report.json",
    )
    payload = report.to_dict()
    REPORT["metrics"]["benchmark"] = payload
    assert report.passed, report.checks
    return {
        "throughput_ratio": report.throughput_ratio,
        "fast_samples_per_second": report.fast_median_samples_per_second,
        "reference_samples_per_second": report.reference_median_samples_per_second,
        "scratch_ratio": report.scratch_ratio,
        "max_error": max(
            report.max_absolute_loss_error,
            report.max_absolute_term_error,
            report.max_absolute_gradient_error,
        ),
    }


def main() -> int:
    scenario("hand-computed loss, direction, gradient and update IDs", check_hand_contract)
    scenario("centralized Decimal high-precision parity", check_high_precision_parity)
    scenario("empty batch and duplicate targets", check_empty_and_duplicates)
    scenario("boundary quantiles and deterministic tie policies", check_boundary_policies_and_quantile_edges)
    scenario("tail batches and checkpoint recovery exactly-once", check_checkpoint_recovery)
    scenario("1.5x throughput and 15% temporary-space gates", check_performance_and_memory)

    REPORT["finished_at"] = datetime.now(timezone.utc).isoformat()
    REPORT["passed"] = not FAILURES
    report_path = ARTIFACTS / "acceptance-report.json"
    report_path.write_text(
        json.dumps(REPORT, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"\nacceptance report: {report_path}")
    if FAILURES:
        print("FAILED checks: " + ", ".join(FAILURES))
        return 1
    print("ALL ACCEPTANCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
