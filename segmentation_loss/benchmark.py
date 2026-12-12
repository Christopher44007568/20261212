"""Accuracy, throughput, and scratch-space acceptance benchmark."""

from __future__ import annotations

import json
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import dice_loss, dice_loss_per_image
from .reference import high_precision_dice_reference
from .sharded import dice_loss_sharded


@dataclass(slots=True)
class BenchmarkReport:
    image_count: int
    spatial_size: int
    rounds: int
    batch_seconds: float
    per_image_seconds: float
    throughput_ratio: float
    batch_throughput: float
    per_image_throughput: float
    input_bytes: int
    scratch_bytes: int
    scratch_ratio: float
    max_loss_difference: float
    max_gradient_difference: float
    checks: dict[str, bool]
    details: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "segmentation-dice-benchmark-v1",
            "passed": self.passed,
            "image_count": self.image_count,
            "spatial_size": self.spatial_size,
            "rounds": self.rounds,
            "batch_seconds": self.batch_seconds,
            "per_image_seconds": self.per_image_seconds,
            "throughput_ratio": self.throughput_ratio,
            "batch_throughput_images_per_second": self.batch_throughput,
            "per_image_throughput_images_per_second": self.per_image_throughput,
            "input_bytes": self.input_bytes,
            "scratch_bytes": self.scratch_bytes,
            "scratch_ratio": self.scratch_ratio,
            "max_loss_difference": self.max_loss_difference,
            "max_gradient_difference": self.max_gradient_difference,
            "checks": dict(self.checks),
            "details": dict(self.details),
        }


def edge_case_fixture() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    shape = (6, 9)
    predictions = np.full((8, *shape), 0.2, dtype=np.float64)
    targets = np.zeros((8, *shape), dtype=np.float64)

    predictions[0].fill(0.2)
    targets[0].fill(0.0)

    predictions[1].fill(0.9)
    targets[1].fill(1.0)

    predictions[2].fill(0.0)
    predictions[2, 0, 0] = 0.73
    targets[2, 0, 0] = 1.0

    predictions[3].fill(0.0)
    targets[3].fill(0.0)

    predictions[4].fill(0.01)
    predictions[4, 4, 7] = 0.999
    targets[4, 4, 7] = 1.0

    predictions[5] = np.linspace(0.0, 1.0, int(np.prod(shape))).reshape(shape)
    targets[5] = np.where(predictions[5] > 0.82, 1.0, 0.0)
    targets[5, 1, 1] = 0.25

    predictions[6].fill(1.0)
    targets[6].fill(1.0)

    predictions[7].fill(0.35)
    targets[7, -1, -1] = 1.0
    targets[7, 0, 0] = 1.0
    ids = tuple(f"edge-image-{index}" for index in range(8))
    return predictions, targets, ids


def _sharded_shuffle_check(
    predictions: np.ndarray,
    targets: np.ndarray,
    ids: tuple[str, ...],
) -> dict[str, Any]:
    shape = predictions.shape[1:]
    spatial = int(np.prod(shape))
    rng = np.random.default_rng(18_001)
    shards: list[dict[str, Any]] = []
    cut1, cut2 = spatial // 3, 2 * spatial // 3
    ranges = [(0, cut1), (cut1, cut2), (cut2, spatial)]
    for image_index, image_id in enumerate(ids):
        for piece_index, (start, stop) in enumerate(ranges):
            indices = np.arange(start, stop, dtype=np.int64)
            shards.append(
                {
                    "shard_id": f"node-{piece_index}-image-{image_index}",
                    "node_id": f"node-{piece_index}",
                    "sequence": (image_index * 3 + piece_index) % 11,
                    "images": [
                        {
                            "fragment_id": f"frag-{image_index}-{piece_index}",
                            "image_id": image_id,
                            "order": image_index,
                            "shape": shape,
                            "pixel_indices": indices.tolist(),
                            "predictions": predictions[image_index]
                            .reshape(-1)[indices]
                            .tolist(),
                            "targets": targets[image_index]
                            .reshape(-1)[indices]
                            .tolist(),
                        }
                    ],
                }
            )
    duplicate = {
        "shard_id": "duplicate-tail",
        "images": [
            {
                "fragment_id": "duplicate-pixel",
                "image_id": ids[-1],
                "order": len(ids) - 1,
                "shape": shape,
                "pixel_indices": [spatial - 1],
                "predictions": [float(predictions[-1].reshape(-1)[-1])],
                "targets": [float(targets[-1].reshape(-1)[-1])],
            }
        ],
    }
    shards.append(duplicate)
    rng.shuffle(shards)
    merged = dice_loss_sharded(shards)
    dense = dice_loss(predictions, targets, image_ids=ids)
    oracle = high_precision_dice_reference(
        predictions, targets, image_ids=ids, smooth=1.0
    )
    loss_difference = float(np.max(np.abs(merged.losses - dense.losses)))
    gradient_difference = float(
        np.max(np.abs(merged.gradients - dense.gradients))
    )
    oracle_loss_difference = float(
        np.max(np.abs(merged.losses - oracle.losses))
    )
    oracle_gradient_difference = float(
        np.max(np.abs(merged.gradients - oracle.gradients))
    )
    return {
        "passed": bool(
            merged.image_ids == ids
            and loss_difference < 1e-6
            and gradient_difference < 1e-6
            and oracle_loss_difference < 1e-6
            and oracle_gradient_difference < 1e-6
            and merged.stats["duplicate_pixels_deduplicated"] == 1
        ),
        "canonical_image_ids": list(merged.image_ids),
        "duplicate_pixels_deduplicated": merged.stats[
            "duplicate_pixels_deduplicated"
        ],
        "max_loss_difference": loss_difference,
        "max_gradient_difference": gradient_difference,
        "oracle_loss_difference": oracle_loss_difference,
        "oracle_gradient_difference": oracle_gradient_difference,
    }


def run_benchmark(
    images: int = 2_048,
    spatial: int = 256,
    rounds: int = 3,
    seed: int = 20_261_212,
) -> BenchmarkReport:
    if images <= 0 or spatial <= 0 or rounds <= 0:
        raise ValueError("images, spatial, and rounds must be positive")

    predictions, targets, ids = edge_case_fixture()
    dense = dice_loss(predictions, targets, image_ids=ids, smooth=1.0)
    oracle = high_precision_dice_reference(
        predictions, targets, image_ids=ids, smooth=1.0
    )
    max_loss_difference = float(np.max(np.abs(dense.losses - oracle.losses)))
    max_gradient_difference = float(
        np.max(np.abs(dense.gradients - oracle.gradients))
    )
    status_match = dense.denominator_status == oracle.denominator_status
    empty_denominator_isolated = bool(
        dense.denominators[0] == dense.prediction_sums[0] + dense.target_sums[0]
        and dense.denominators[3] == 0.0
        and dense.losses[0] == 0.0
        and dense.losses[3] == 0.0
    )
    tiny_region_retained = bool(
        dense.target_sums[2] == 1.0 and dense.target_sums[4] == 1.0
    )
    tail_aligned = bool(
        dense.image_ids[-1] == "edge-image-7"
        and dense.target_sums[-1] == 2.0
        and np.all(dense.gradients[-1][targets[-1] == 0.0] > 0.0)
    )
    sharded = _sharded_shuffle_check(predictions, targets, ids)

    rng = np.random.default_rng(seed)
    shape = (images, spatial)
    pred = rng.random(shape, dtype=np.float64)
    target = (rng.random(shape) > 0.82).astype(np.float64)
    target[0].fill(0.0)
    target[1, 0] = 1.0
    target[-1].fill(1.0)
    sample_ids = tuple(f"bench-{index:06d}" for index in range(images))

    warm = dice_loss(pred[:16], target[:16])
    dice_loss_per_image(pred[:8], target[:8])
    if warm.losses.size != 16:
        raise RuntimeError("benchmark warmup returned an invalid result")

    batch_times: list[float] = []
    single_times: list[float] = []
    batch_result = None
    for _ in range(rounds):
        started = time.perf_counter()
        batch_result = dice_loss(
            pred, target, image_ids=sample_ids, chunk_elements=65_536
        )
        batch_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        single_result = dice_loss_per_image(pred, target, image_ids=sample_ids)
        single_times.append(time.perf_counter() - started)
    assert batch_result is not None and single_result.losses.size == images

    batch_seconds = statistics.median(batch_times)
    per_image_seconds = statistics.median(single_times)
    throughput_ratio = per_image_seconds / batch_seconds
    input_bytes = int(pred.nbytes + target.nbytes)
    scratch_bytes = int(batch_result.stats["estimated_scratch_bytes"])
    scratch_ratio = scratch_bytes / input_bytes

    tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    measured_result = dice_loss(
        pred, target, image_ids=sample_ids, chunk_elements=65_536
    )
    _, observed_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    observed_peak_extra = max(0, int(observed_peak - before))
    observed_peak_ratio = observed_peak_extra / input_bytes
    if measured_result.image_count != images:
        raise RuntimeError("memory measurement returned an invalid result")

    parity_passed = max(
        max_loss_difference, max_gradient_difference
    ) < 1e-6 and status_match
    checks = {
        "high_precision_parity": parity_passed,
        "single_pixel_and_tiny_regions_retained": tiny_region_retained,
        "empty_denominator_per_image": empty_denominator_isolated,
        "tail_image_identity_aligned": tail_aligned,
        "sharded_reorder_and_duplicate_pixels": sharded["passed"],
        "throughput_at_least_1_5x": throughput_ratio >= 1.5,
        "scratch_below_1_2x_input": scratch_ratio < 1.2,
    }
    report = BenchmarkReport(
        image_count=images,
        spatial_size=spatial,
        rounds=rounds,
        batch_seconds=batch_seconds,
        per_image_seconds=per_image_seconds,
        throughput_ratio=throughput_ratio,
        batch_throughput=images / batch_seconds,
        per_image_throughput=images / per_image_seconds,
        input_bytes=input_bytes,
        scratch_bytes=scratch_bytes,
        scratch_ratio=scratch_ratio,
        max_loss_difference=max_loss_difference,
        max_gradient_difference=max_gradient_difference,
        checks=checks,
        details={
            "edge_case_image_ids": list(ids),
            "edge_case_denominator_status": list(dense.denominator_status),
            "edge_case_valid_pixels": dense.valid_pixels.tolist(),
            "edge_case_target_sums": dense.target_sums.tolist(),
            "sharded_check": sharded,
            "batch_times": batch_times,
            "per_image_times": single_times,
            "observed_peak_extra_bytes": observed_peak_extra,
            "observed_peak_ratio_including_output": observed_peak_ratio,
        },
    )
    return report


def write_report(report: BenchmarkReport, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
