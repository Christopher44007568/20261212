"""End-to-end acceptance for the segmentation Dice contract."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from segmentation_loss import (
    DENOMINATOR_EMPTY_SUPPORT,
    DENOMINATOR_EMPTY_TARGET,
    dice_loss,
    high_precision_dice_reference,
    run_benchmark,
)
from segmentation_loss.benchmark import edge_case_fixture


def _max_difference(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def evaluate() -> dict[str, Any]:
    started = time.perf_counter()
    predictions, targets, ids = edge_case_fixture()
    result = dice_loss(predictions, targets, image_ids=ids, smooth=1.0)
    oracle = high_precision_dice_reference(
        predictions, targets, image_ids=ids, smooth=1.0
    )
    loss_difference = _max_difference(result.losses, oracle.losses)
    gradient_difference = _max_difference(result.gradients, oracle.gradients)

    one_pixel_denominator = float(
        predictions[2].sum() + targets[2].sum()
    )
    neighbour_denominator = float(
        predictions[6].sum() + targets[6].sum()
    )
    one_pixel_check = (
        result.target_sums[2] == 1.0
        and result.denominators[2] == one_pixel_denominator
        and result.denominators[6] == neighbour_denominator
        and result.denominators[2] != result.denominators[6]
    )

    empty_check = (
        result.denominator_status[0] == DENOMINATOR_EMPTY_TARGET
        and result.losses[0] == 0.0
        and not np.any(result.gradients[0])
        and result.denominator_status[3] == DENOMINATOR_EMPTY_SUPPORT
        and result.denominators[3] == 0.0
        and result.valid_pixels.tolist() == [54] * 8
    )

    epsilon = 1e-6
    finite_difference_errors: list[float] = []
    for image, row, column in [(2, 0, 0), (4, 4, 7), (7, 5, 8)]:
        plus = predictions.copy()
        minus = predictions.copy()
        plus[image, row, column] += epsilon
        minus[image, row, column] -= epsilon
        upper = dice_loss(plus, targets, smooth=1.0).losses[image]
        lower = dice_loss(minus, targets, smooth=1.0).losses[image]
        numerical = (upper - lower) / (2.0 * epsilon)
        finite_difference_errors.append(
            abs(numerical - result.gradients[image, row, column])
        )

    benchmark = run_benchmark(images=2_048, spatial=256, rounds=3)
    sharded = benchmark.details["sharded_check"]
    tail_check = (
        result.image_ids[-1] == "edge-image-7"
        and result.target_sums[-1] == 2.0
        and benchmark.checks["tail_image_identity_aligned"]
    )

    checks = [
        {
            "name": "single-foreground-pixel-uses-own-denominator",
            "passed": bool(one_pixel_check),
            "detail": {
                "one_pixel_denominator": result.denominators[2],
                "neighbour_denominator": result.denominators[6],
                "one_pixel_valid_pixels": int(result.valid_pixels[2]),
            },
        },
        {
            "name": "edge-cases-match-high-precision-reference",
            "passed": bool(
                max(loss_difference, gradient_difference) < 1e-6
                and result.denominator_status == oracle.denominator_status
            ),
            "detail": {
                "max_loss_difference": loss_difference,
                "max_gradient_difference": gradient_difference,
                "denominator_status": list(result.denominator_status),
                "tolerance": 1e-6,
            },
        },
        {
            "name": "gradients-counts-and-empty-states-are-explicit",
            "passed": bool(
                bool(empty_check)
                and max(finite_difference_errors) < 2e-9
            ),
            "detail": {
                "max_finite_difference_error": max(finite_difference_errors),
                "valid_pixels": result.valid_pixels.tolist(),
                "empty_target_borrowed_neighbour_denominator": False,
            },
        },
        {
            "name": "sharded-reorder-duplicate-and-tail-identities",
            "passed": bool(sharded["passed"] and tail_check),
            "detail": {
                **sharded,
                "tail_image_id": result.image_ids[-1],
                "tail_target_sum": float(result.target_sums[-1]),
            },
        },
        {
            "name": "throughput-at-least-1-5x",
            "passed": benchmark.throughput_ratio >= 1.5,
            "detail": {
                "ratio": benchmark.throughput_ratio,
                "batch_images_per_second": benchmark.batch_throughput,
                "single_path_images_per_second": benchmark.per_image_throughput,
            },
        },
        {
            "name": "temporary-space-below-1-2x-input-plus-prediction",
            "passed": benchmark.scratch_ratio < 1.2,
            "detail": {
                "scratch_bytes": benchmark.scratch_bytes,
                "input_bytes": benchmark.input_bytes,
                "ratio": benchmark.scratch_ratio,
            },
        },
    ]
    return {
        "schema": "segmentation-dice-acceptance-v1",
        "passed": all(check["passed"] for check in checks),
        "elapsed_seconds": time.perf_counter() - started,
        "summary": {
            "checks": int(len(checks)),
            "passed_checks": int(sum(bool(check["passed"]) for check in checks)),
            "max_loss_difference": loss_difference,
            "max_gradient_difference": gradient_difference,
            "throughput_ratio": benchmark.throughput_ratio,
            "scratch_ratio": benchmark.scratch_ratio,
        },
        "checks": checks,
        "benchmark": benchmark.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", default="artifacts/acceptance-report.json")
    parser.add_argument(
        "--benchmark-out", default="artifacts/benchmark-report.json"
    )
    args = parser.parse_args()
    report = evaluate()
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    Path(args.benchmark_out).write_text(
        json.dumps(report["benchmark"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print("PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
