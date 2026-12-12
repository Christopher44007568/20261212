from __future__ import annotations

import json

import numpy as np
import pytest

from segmentation_loss import dice_loss, high_precision_dice_reference


def _assert_reference_parity(actual, expected):
    np.testing.assert_allclose(actual.losses, expected.losses, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        actual.gradients, expected.gradients, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        actual.denominators, expected.denominators, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        actual.numerators, expected.numerators, rtol=0.0, atol=1e-12
    )
    assert actual.denominator_status == expected.denominator_status
    assert actual.valid_pixels.tolist() == expected.valid_pixels.tolist()


def test_random_soft_masks_match_80_digit_reference():
    rng = np.random.default_rng(8128)
    predictions = rng.random((9, 5, 6))
    targets = rng.random((9, 5, 6))
    targets[0] = 0.0
    targets[1] = 1.0
    targets[2] = 0.0
    targets[2, 3, 4] = 1.0
    valid = rng.random((9, 5, 6)) > 0.12
    ids = [f"oracle-{index}" for index in range(9)]
    actual = dice_loss(
        predictions, targets, valid=valid, image_ids=ids, smooth=0.25
    )
    expected = high_precision_dice_reference(
        predictions, targets, valid=valid, image_ids=ids, smooth=0.25
    )
    _assert_reference_parity(actual, expected)
    assert np.max(np.abs(actual.gradients - expected.gradients)) < 1e-12


@pytest.mark.parametrize("smooth", [0.0, 1e-12, 1.0, 17.0])
def test_reference_contract_holds_across_smoothing(smooth):
    rng = np.random.default_rng(277 + int(smooth * 10))
    predictions = rng.uniform(0.01, 0.99, size=(4, 4, 4))
    targets = (rng.random((4, 4, 4)) > 0.7).astype(np.float64)
    actual = dice_loss(predictions, targets, smooth=smooth)
    expected = high_precision_dice_reference(
        predictions, targets, smooth=smooth
    )
    assert np.max(np.abs(actual.losses - expected.losses)) < 1e-12
    assert np.max(np.abs(actual.gradients - expected.gradients)) < 1e-12


def test_logit_gradient_matches_reference():
    rng = np.random.default_rng(8129)
    logits = rng.normal(scale=2.0, size=(3, 6, 7))
    targets = (rng.random((3, 6, 7)) > 0.8).astype(np.float64)
    actual = dice_loss(logits, targets, from_logits=True, smooth=0.5)
    expected = high_precision_dice_reference(
        logits, targets, from_logits=True, smooth=0.5
    )
    assert np.max(np.abs(actual.losses - expected.losses)) < 1e-12
    assert np.max(np.abs(actual.gradients - expected.gradients)) < 1e-12
    json.dumps(expected.to_jsonable())
