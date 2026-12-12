from __future__ import annotations

import random

import numpy as np
import pytest

from segmentation_loss import (
    DENOMINATOR_EMPTY_TARGET,
    DuplicatePixelError,
    ImageIdentityError,
    IncompleteImageError,
    dice_loss,
    dice_loss_sharded,
)


def make_shards(predictions, targets, ids, pieces=4, duplicate=False):
    spatial = int(np.prod(predictions.shape[1:]))
    cuts = np.linspace(0, spatial, pieces + 1, dtype=int)
    shards = []
    for image_index, image_id in enumerate(ids):
        for piece in range(pieces):
            indices = np.arange(cuts[piece], cuts[piece + 1])
            shards.append(
                {
                    "shard_id": f"node-{piece}-{image_index}",
                    "node_id": f"node-{piece}",
                    "sequence": random.Random(piece).randrange(100),
                    "images": [
                        {
                            "fragment_id": f"{image_id}-{piece}",
                            "image_id": image_id,
                            "order": image_index,
                            "shape": predictions.shape[1:],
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
    if duplicate:
        flat = predictions[-1].reshape(-1)
        flat_target = targets[-1].reshape(-1)
        shards.append(
            {
                "shard_id": "duplicate-node",
                "images": [
                    {
                        "image_id": ids[-1],
                        "order": len(ids) - 1,
                        "shape": predictions.shape[1:],
                        "pixel_indices": [0],
                        "predictions": [float(flat[0])],
                        "targets": [float(flat_target[0])],
                    }
                ],
            }
        )
    random.Random(991).shuffle(shards)
    return shards


def test_shuffled_nodes_and_tail_match_dense_path():
    rng = np.random.default_rng(919)
    predictions = rng.random((7, 4, 5))
    targets = (rng.random((7, 4, 5)) > 0.8).astype(np.float64)
    targets[0] = 0.0
    targets[2] = 1.0
    targets[2] = 0.0
    targets[2, 3, 4] = 1.0
    ids = tuple(f"shard-image-{index}" for index in range(7))
    shards = make_shards(predictions, targets, ids, pieces=3, duplicate=True)
    merged = dice_loss_sharded(shards)
    dense = dice_loss(predictions, targets, image_ids=ids)

    assert merged.image_ids == ids
    np.testing.assert_allclose(merged.losses, dense.losses, atol=1e-15)
    np.testing.assert_allclose(merged.gradients, dense.gradients, atol=1e-15)
    assert merged.denominator_status == dense.denominator_status
    assert merged.stats["duplicate_pixels_deduplicated"] == 1
    assert merged.stats["temporary_ratio"] < 1.2


def test_empty_image_keeps_its_own_sharded_denominator():
    predictions = np.array([[[0.4, 0.4]], [[0.9, 0.1]]])
    targets = np.array([[[0.0, 0.0]], [[1.0, 0.0]]])
    shards = make_shards(predictions, targets, ("empty", "tiny"), pieces=2)
    result = dice_loss_sharded(shards)
    assert result.image_ids == ("empty", "tiny")
    assert result.losses[0] == 0.0
    np.testing.assert_array_equal(result.gradients[0], 0.0)
    assert result.denominators[0] == pytest.approx(0.8)
    assert result.denominators[1] == pytest.approx(2.0)
    assert result.denominator_status[0] == DENOMINATOR_EMPTY_TARGET


def test_conflicting_duplicate_pixel_is_rejected():
    shards = [
        {
            "shard_id": "a",
            "images": [
                {
                    "image_id": "img",
                    "shape": [2],
                    "pixel_indices": [0, 1],
                    "predictions": [0.2, 0.3],
                    "targets": [1.0, 0.0],
                }
            ],
        },
        {
            "shard_id": "b",
            "images": [
                {
                    "image_id": "img",
                    "shape": [2],
                    "pixel_indices": [0],
                    "predictions": [0.9],
                    "targets": [1.0],
                }
            ],
        },
    ]
    with pytest.raises(DuplicatePixelError, match="conflicting"):
        dice_loss_sharded(shards)


def test_incomplete_tail_image_is_rejected_instead_of_shifted():
    shards = [
        {
            "shard_id": "short-tail",
            "images": [
                {
                    "image_id": "tail",
                    "shape": [2, 2],
                    "pixel_indices": [0, 1, 2],
                    "predictions": [0.1, 0.2, 0.3],
                    "targets": [0.0, 0.0, 1.0],
                }
            ],
        }
    ]
    with pytest.raises(IncompleteImageError, match="missing 1"):
        dice_loss_sharded(shards)


def test_conflicting_shape_and_order_are_identity_errors():
    base = {
        "image_id": "identity",
        "shape": [2],
        "pixel_indices": [0, 1],
        "predictions": [0.1, 0.2],
        "targets": [0.0, 1.0],
        "order": 0,
    }
    with pytest.raises(ImageIdentityError, match="conflicting shapes"):
        dice_loss_sharded(
            [
                {"images": [base]},
                {"images": [{**base, "shape": [3]}]},
            ]
        )
    with pytest.raises(ImageIdentityError, match="conflicting order"):
        dice_loss_sharded([{"images": [base, {**base, "order": 1}]}])


def test_partial_coverage_can_explicitly_default_missing_pixels_to_zero():
    shards = [
        {
            "images": [
                {
                    "image_id": "sparse",
                    "shape": [3],
                    "pixel_indices": [0, 2],
                    "predictions": [0.5, 0.25],
                    "targets": [1.0, 0.0],
                }
            ]
        }
    ]
    result = dice_loss_sharded(shards, require_complete=False)
    assert result.valid_pixels.tolist() == [3]
    assert result.prediction_sums.tolist() == [0.75]
