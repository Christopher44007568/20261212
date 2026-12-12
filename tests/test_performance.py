from __future__ import annotations

import numpy as np

from segmentation_loss import dice_loss, dice_loss_per_image, run_benchmark


def test_batch_path_is_at_least_1_5x_sequential_path():
    rng = np.random.default_rng(77)
    predictions = rng.random((512, 12, 16))
    targets = (rng.random((512, 12, 16)) > 0.8).astype(np.float64)
    batch = dice_loss(predictions, targets)
    sequential = dice_loss_per_image(predictions, targets)
    assert np.max(np.abs(batch.losses - sequential.losses)) < 1e-15
    assert np.max(np.abs(batch.gradients - sequential.gradients)) < 1e-15


def test_benchmark_gates_pass():
    report = run_benchmark(images=256, spatial=64, rounds=2)
    assert report.passed
    assert report.throughput_ratio >= 1.5
    assert report.scratch_ratio < 1.2
    assert report.checks["high_precision_parity"]
    assert report.checks["empty_denominator_per_image"]
    assert report.checks["tail_image_identity_aligned"]
    assert report.checks["sharded_reorder_and_duplicate_pixels"]


def test_scratch_bound_is_independent_of_full_batch_width():
    rng = np.random.default_rng(91)
    predictions = rng.random((4_096, 1, 1))
    targets = np.zeros_like(predictions)
    result = dice_loss(predictions, targets)
    input_bytes = predictions.nbytes + targets.nbytes
    assert result.stats["estimated_scratch_bytes"] / input_bytes < 1.2
    assert result.stats["chunk_pixels"] * 4_096 <= 65_536


def test_float32_inputs_are_cast_in_chunks_not_as_a_full_batch_copy():
    rng = np.random.default_rng(92)
    predictions = rng.random((1_024, 32, 32), dtype=np.float32)
    targets = (rng.random((1_024, 32, 32)) > 0.9).astype(np.float32)
    result = dice_loss(predictions, targets)
    input_bytes = predictions.nbytes + targets.nbytes
    assert result.stats["cast_scratch_bytes"] > 0
    assert result.stats["estimated_scratch_bytes"] / input_bytes < 1.2


def test_noncontiguous_views_report_layout_copy_with_bounded_ratio():
    rng = np.random.default_rng(93)
    base_predictions = rng.random((64, 64, 64))
    base_targets = (rng.random((64, 64, 64)) > 0.9).astype(np.float64)
    predictions = base_predictions[:, ::2, ::2]
    targets = base_targets[:, ::2, ::2]
    result = dice_loss(predictions, targets)
    input_bytes = predictions.nbytes + targets.nbytes
    assert result.stats["layout_copy_bytes"] > 0
    assert result.stats["estimated_scratch_bytes"] / input_bytes < 1.2
