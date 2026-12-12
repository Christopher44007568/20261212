from __future__ import annotations

import math

import numpy as np
import pytest

from segmentation_loss import (
    DENOMINATOR_EMPTY_SUPPORT,
    DENOMINATOR_EMPTY_TARGET,
    DENOMINATOR_NONEMPTY,
    ImageIdentityError,
    NonFiniteValueError,
    SegmentationLossError,
    ShapeMismatchError,
    dice_loss,
    dice_loss_per_image,
)


def test_single_foreground_pixel_never_uses_neighbour_denominator():
    predictions = np.array(
        [
            [[0.8, 0.2], [0.1, 0.3]],
            [[1.0, 1.0], [1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    targets = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0, 1.0], [1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    result = dice_loss(predictions, targets, image_ids=["tiny", "full"])

    expected_denominator = float(predictions[0].sum() + targets[0].sum())
    expected_numerator = float(2.0 * (predictions[0] * targets[0]).sum())
    expected_loss = 1.0 - (expected_numerator + 1.0) / (
        expected_denominator + 1.0
    )
    assert result.denominators[0] == expected_denominator
    assert result.numerators[0] == expected_numerator
    assert result.losses[0] == pytest.approx(expected_loss, abs=1e-15)
    assert result.denominators[0] < result.denominators[1]
    assert result.denominator_status == (
        DENOMINATOR_NONEMPTY,
        DENOMINATOR_NONEMPTY,
    )
    assert result.denominator_scope == ("per_image", "per_image")

    standalone = dice_loss(predictions[:1], targets[:1], image_ids=["tiny"])
    neighbour = dice_loss(predictions[1:], targets[1:], image_ids=["full"])
    np.testing.assert_array_equal(result.gradients[0], standalone.gradients[0])
    np.testing.assert_array_equal(result.gradients[1], neighbour.gradients[0])


def test_empty_target_has_zero_loss_and_zero_gradient_without_borrowing():
    predictions = np.array(
        [
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.9, 0.2], [0.1, 0.0]],
        ]
    )
    targets = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
        ]
    )
    result = dice_loss(predictions, targets)
    assert result.losses[0] == 0.0
    np.testing.assert_array_equal(result.gradients[0], 0.0)
    assert result.denominators[0] == 2.0
    assert result.denominators[0] != result.denominators[1]
    assert result.denominator_status[0] == DENOMINATOR_EMPTY_TARGET
    assert result.valid_pixels.tolist() == [4, 4]


def test_all_background_and_all_foreground_are_distinct_states():
    predictions = np.array(
        [
            np.zeros((3, 4)),
            np.ones((3, 4)),
        ]
    )
    targets = np.array(
        [
            np.zeros((3, 4)),
            np.ones((3, 4)),
        ]
    )
    result = dice_loss(predictions, targets)
    assert result.losses.tolist() == [0.0, 0.0]
    assert result.denominators.tolist() == [0.0, 24.0]
    assert result.denominator_status == (
        DENOMINATOR_EMPTY_SUPPORT,
        DENOMINATOR_NONEMPTY,
    )
    np.testing.assert_array_equal(result.gradients[0], 0.0)
    assert np.all(result.gradients[1] < 0.0)


def test_soft_empty_target_policy_uses_its_own_prediction_sum():
    predictions = np.array([[[0.25, 0.25]], [[0.9, 0.9]]])
    targets = np.zeros_like(predictions)
    result = dice_loss(predictions, targets, empty_target_policy="smooth")
    assert result.denominator_status[0] == DENOMINATOR_EMPTY_TARGET
    assert result.losses[0] == pytest.approx(0.5 / 1.5)
    assert result.losses[1] == pytest.approx(1.8 / 2.8)
    assert np.all(result.gradients[0] > 0.0)


def test_tiny_one_pixel_region_is_not_pruned_or_merged():
    rng = np.random.default_rng(51)
    predictions = rng.random((5, 8, 9))
    targets = (rng.random((5, 8, 9)) > 0.92).astype(np.float64)
    targets[:] = 0.0
    targets[2, 7, 8] = 1.0
    result = dice_loss(predictions, targets)
    assert result.target_sums[2] == 1.0
    assert result.valid_pixels[2] == 72
    assert result.losses[2] > 0.0
    assert np.count_nonzero(result.gradients[2]) == 72


def test_tail_image_keeps_identity_and_gradient_position():
    rng = np.random.default_rng(72)
    predictions = rng.random((6, 5, 7))
    targets = (rng.random((6, 5, 7)) > 0.8).astype(np.float64)
    ids = [f"tail-check-{index}" for index in range(6)]
    result = dice_loss(predictions, targets, image_ids=ids)
    tail = dice_loss(
        predictions[-1:], targets[-1:], image_ids=[ids[-1]]
    )
    assert result.image_ids[-1] == ids[-1]
    assert result.losses[-1] == tail.losses[0]
    np.testing.assert_array_equal(result.gradients[-1], tail.gradients[0])
    assert result.valid_pixels[-1] == 35


def test_batch_and_sequential_paths_match():
    rng = np.random.default_rng(2026)
    predictions = rng.random((11, 6, 7))
    targets = (rng.random((11, 6, 7)) > 0.75).astype(np.float64)
    batch = dice_loss(predictions, targets, smooth=0.7)
    sequential = dice_loss_per_image(predictions, targets, smooth=0.7)
    np.testing.assert_allclose(batch.losses, sequential.losses, atol=1e-15)
    np.testing.assert_allclose(batch.gradients, sequential.gradients, atol=1e-15)
    assert batch.denominator_status == sequential.denominator_status


@pytest.mark.parametrize("shape", [(0, 4, 5), (3, 0, 5), (3, 4, 0)])
def test_empty_batch_or_spatial_dimension_is_representable(shape):
    predictions = np.zeros(shape)
    targets = np.zeros(shape)
    result = dice_loss(predictions, targets)
    assert result.gradients.shape == shape
    if shape[0] == 0:
        assert result.image_count == 0
        assert result.loss == 0.0
    else:
        assert np.all(result.valid_pixels == 0)


@pytest.mark.parametrize(
    ("predictions", "targets", "message"),
    [
        ([[0.1, 0.2]], [[0.1]], "shape"),
        ([[float("nan")]], [[1.0]], "NaN"),
        ([[1.2]], [[1.0]], "probabilities"),
        ([[0.5]], [[1.4]], "target"),
    ],
)
def test_validation_errors(predictions, targets, message):
    with pytest.raises((ShapeMismatchError, NonFiniteValueError,
                        SegmentationLossError), match=message):
        dice_loss(predictions, targets)


def test_duplicate_dense_image_identity_is_rejected():
    with pytest.raises(ImageIdentityError, match="unique"):
        dice_loss([[[0.5]], [[0.5]]], [[[1.0]], [[0.0]]],
                  image_ids=["same", "same"])


def test_boolean_binary_masks_are_accepted():
    predictions = np.array([[[0.8, 0.1], [0.2, 0.0]]], dtype=np.float32)
    targets = np.array([[[True, False], [True, False]]])
    result = dice_loss(predictions, targets)
    assert result.target_sums.tolist() == [2.0]
    assert result.losses[0] == pytest.approx(1.0 - 3.0 / 4.1)


def test_valid_mask_ignore_index_and_counts():
    predictions = np.array([[[0.6, 0.2, 0.1], [0.9, 0.3, 0.4]]])
    targets = np.array([[[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]])
    valid = np.array([[[True, True, True], [False, True, True]]])
    result = dice_loss(
        predictions, targets, valid=valid, ignore_index=-1
    )
    assert result.valid_pixels.tolist() == [4]
    assert result.target_sums.tolist() == [2.0]
    assert result.gradients[0, 1, 0] == 0.0
    assert result.gradients[0, 0, 2] == 0.0


def test_all_invalid_pixels_have_no_denominator_and_no_gradient():
    predictions = np.full((1, 2, 3), 0.7)
    targets = np.ones((1, 2, 3))
    valid = np.zeros((1, 2, 3), dtype=bool)
    result = dice_loss(predictions, targets, valid=valid)
    assert result.valid_pixels.tolist() == [0]
    assert result.denominators.tolist() == [0.0]
    assert result.denominator_status[0] == "per_image_no_valid_pixels"
    assert result.losses[0] == 0.0
    np.testing.assert_array_equal(result.gradients, 0.0)


def test_mask_keyword_alias_matches_valid():
    predictions = np.array([[[0.6, 0.2], [0.4, 0.1]]])
    targets = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    mask = np.array([[[True, False], [False, True]]])
    through_mask = dice_loss(predictions, targets, mask=mask)
    through_valid = dice_loss(predictions, targets, valid=mask)
    np.testing.assert_array_equal(through_mask.losses, through_valid.losses)
    np.testing.assert_array_equal(
        through_mask.gradients, through_valid.gradients
    )


def test_prediction_target_logits_and_epsilon_keyword_aliases():
    logits = np.array([[[0.0, 1.0], [-1.0, 2.0]]])
    target_mask = np.array([[[0.0, 1.0], [0.0, 1.0]]])
    through_aliases = dice_loss(
        prediction=logits,
        target=target_mask,
        logits=True,
        epsilon=0.25,
    )
    positional = dice_loss(
        logits,
        target_mask,
        from_logits=True,
        smooth=0.25,
    )
    np.testing.assert_array_equal(through_aliases.losses, positional.losses)
    np.testing.assert_array_equal(
        through_aliases.gradients, positional.gradients
    )


def test_gradient_matches_central_finite_difference():
    rng = np.random.default_rng(9001)
    predictions = rng.uniform(0.05, 0.95, size=(2, 4, 5))
    targets = rng.random((2, 4, 5))
    result = dice_loss(predictions, targets, smooth=0.31)
    epsilon = 1e-6
    for image, row, column in [(0, 1, 2), (1, 3, 4)]:
        plus = predictions.copy()
        minus = predictions.copy()
        plus[image, row, column] += epsilon
        minus[image, row, column] -= epsilon
        upper = dice_loss(plus, targets, smooth=0.31).losses[image]
        lower = dice_loss(minus, targets, smooth=0.31).losses[image]
        numerical = (upper - lower) / (2.0 * epsilon)
        assert numerical == pytest.approx(
            result.gradients[image, row, column], abs=2e-9
        )
