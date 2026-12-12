import json

import numpy as np
import pytest

from quantile_regression import (
    DIRECTION_ABOVE_TARGET,
    DIRECTION_BOUNDARY,
    DIRECTION_BELOW_TARGET,
    central_high_precision_reference,
    quantile_loss_batch,
    quantile_loss_per_sample,
)


def assert_parity(fast, reference):
    np.testing.assert_array_equal(fast.direction_states, reference.direction_states)
    np.testing.assert_array_equal(fast.update_ids, reference.update_ids)
    np.testing.assert_allclose(
        fast.loss_terms, reference.loss_terms, rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        fast.gradients, reference.gradients, rtol=0.0, atol=1e-15
    )
    assert fast.loss == pytest.approx(reference.loss, abs=1e-15)


def test_hand_computed_pinball_values_and_directions():
    predictions = np.array(
        [
            [1.0, 2.0],  # exact at q=0.1, above target at q=0.5
            [2.0, 3.0],  # below target at q=0.1, exact at q=0.5
            [3.0, 4.0],  # exact at q=0.1, above target at q=0.5
        ]
    )
    targets = np.array([1.0, 3.0, 3.0])
    quantiles = [0.1, 0.5]

    result = quantile_loss_batch(predictions, targets, quantiles)

    expected_terms = np.array(
        [
            [0.0, 0.5],
            [0.1, 0.0],
            [0.0, 0.5],
        ]
    )
    expected_gradients = np.array(
        [
            [0.0, 0.5],
            [-0.1, 0.0],
            [0.0, 0.5],
        ]
    )
    expected_directions = np.array(
        [
            [DIRECTION_BOUNDARY, DIRECTION_ABOVE_TARGET],
            [DIRECTION_BELOW_TARGET, DIRECTION_BOUNDARY],
            [DIRECTION_BOUNDARY, DIRECTION_ABOVE_TARGET],
        ],
        dtype=np.int8,
    )
    np.testing.assert_allclose(result.loss_terms, expected_terms)
    np.testing.assert_allclose(result.gradients, expected_gradients)
    np.testing.assert_array_equal(result.direction_states, expected_directions)
    assert result.loss == pytest.approx(1.1 / 6.0)
    np.testing.assert_array_equal(
        result.update_ids,
        np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64),
    )
    assert result.direction_counts == {
        "prediction_below_target": 1,
        "boundary": 3,
        "prediction_above_target": 2,
    }


@pytest.mark.parametrize(
    ("policy", "expected_gradient"),
    [("zero", 0.0), ("left", -0.25), ("right", 0.75)],
)
def test_exact_boundary_policy_is_deterministic(policy, expected_gradient):
    result = quantile_loss_batch(
        [[1.0]], [1.0], [0.25], boundary_policy=policy
    )
    assert result.direction_states[0, 0] == DIRECTION_BOUNDARY
    assert result.loss_terms[0, 0] == 0.0
    assert result.gradients[0, 0] == expected_gradient


def test_boundary_quantiles_zero_and_one():
    predictions = np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 2.0]])
    targets = np.array([2.0, 1.0])
    quantiles = [0.0, 0.5, 1.0]

    result = quantile_loss_batch(predictions, targets, quantiles)
    reference = quantile_loss_per_sample(predictions, targets, quantiles)
    assert_parity(result, reference)

    # Row 0, q=0: target above prediction, but tau=0 makes the loss and slope zero.
    assert result.direction_states[0, 0] == DIRECTION_BELOW_TARGET
    assert result.loss_terms[0, 0] == 0.0
    assert result.gradients[0, 0] == 0.0

    # Row 0, q=1: exact boundary uses the zero subgradient by default.
    assert result.direction_states[0, 2] == DIRECTION_BOUNDARY
    assert result.gradients[0, 2] == 0.0

    # Row 1, q=1: prediction 2 is above target 1, but (1-tau)=0.
    assert result.direction_states[1, 2] == DIRECTION_ABOVE_TARGET
    assert result.loss_terms[1, 2] == 0.0
    assert result.gradients[1, 2] == 0.0


@pytest.mark.parametrize(
    ("base", "delta"),
    [
        (0.0, 1e-300),
        (0.0, 1e-12),
        (0.0, 1e-9),
        (1.0, np.nextafter(1.0, 2.0) - 1.0),
        (100.0, 1e-10),
    ],
)
def test_tiny_residual_direction_does_not_flip(base, delta):
    for sign in (1.0, -1.0):
        result = quantile_loss_batch(
            [[base]],
            [base + sign * delta],
            [0.5],
        )
        expected = DIRECTION_BELOW_TARGET if sign > 0 else DIRECTION_ABOVE_TARGET
        assert result.direction_states[0, 0] == expected
        assert result.residuals[0, 0] * sign > 0


def test_duplicate_targets_remain_independent_cells():
    targets = [0.5, 0.5, 0.5, 0.5]
    predictions = [[0.0], [1.0], [0.5], [0.5]]
    result = quantile_loss_batch(
        predictions,
        targets,
        [0.5],
        sample_ids=["dup-0", "dup-1", "dup-2", "dup-3"],
    )
    np.testing.assert_allclose(
        result.loss_terms.ravel(), [0.25, 0.25, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        result.update_ids.ravel(), [0, 1, 2, 3]
    )
    assert result.sample_ids == ["dup-0", "dup-1", "dup-2", "dup-3"]


@pytest.mark.parametrize("size", [0, 1, 2, 7, 64, 4095, 4096, 4097, 10_007])
def test_tail_sizes_match_per_sample_reference(size):
    rng = np.random.default_rng(19_19 + size)
    quantiles = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    targets = rng.normal(scale=20.0, size=size)
    predictions = targets[:, None] + rng.normal(
        scale=3.0, size=(size, quantiles.size)
    )
    if size:
        predictions[-1, :] = targets[-1] + np.array(
            [0.0, 1e-12, -1e-12, np.nextafter(0.0, 1.0), 0.0]
        )

    fast = quantile_loss_batch(predictions, targets, quantiles)
    reference = quantile_loss_per_sample(predictions, targets, quantiles)
    assert_parity(fast, reference)


def test_empty_batch_contract():
    result = quantile_loss_batch([], [], [0.1, 0.5, 0.9])
    assert result.cell_count == 0
    assert result.loss == 0.0
    assert result.total_loss == 0.0
    assert result.predictions.shape == (0, 3)
    assert result.residuals.shape == (0, 3)
    assert result.direction_states.shape == (0, 3)
    assert result.gradients.shape == (0, 3)
    assert result.update_ids.shape == (0, 3)
    assert np.all(result.loss_by_quantile == 0.0)
    assert result.direction_counts == {
        "prediction_below_target": 0,
        "boundary": 0,
        "prediction_above_target": 0,
    }
    assert result.records() == []
    json.dumps(result.to_jsonable(), ensure_ascii=False)


def test_random_fuzz_matches_decimal_high_precision():
    rng = np.random.default_rng(20261212)
    n = 250
    q = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    targets = rng.normal(scale=100.0, size=n)
    predictions = targets[:, None] + rng.normal(
        scale=25.0, size=(n, q.size)
    )
    # Add exact and near-exact rows across the matrix.
    predictions[0, :] = targets[0]
    predictions[1, 3] = targets[1]
    predictions[-1, :] = targets[-1] + 1e-10

    fast = quantile_loss_batch(predictions, targets, q)
    reference = quantile_loss_per_sample(predictions, targets, q)
    oracle = central_high_precision_reference(predictions, targets, q)
    assert_parity(fast, reference)
    assert np.max(np.abs(fast.loss_terms - oracle.loss_terms)) < 1e-12
    assert np.max(np.abs(fast.gradients - oracle.gradients)) == 0.0
    assert abs(fast.loss - oracle.loss) < 1e-12


@pytest.mark.parametrize(
    ("predictions", "targets", "quantiles", "message"),
    [
        ([[1.0]], [1.0], [1.1], "quantiles"),
        ([[1.0]], [1.0], [-0.1], "quantiles"),
        ([[np.nan]], [1.0], [0.5], "NaN"),
        ([[1.0]], [np.inf], [0.5], "infinity"),
        ([[1.0, 2.0]], [1.0], [0.5], "shape"),
        ([[1.0]], [1.0, 2.0], [0.5], "shape"),
    ],
)
def test_validation_errors(predictions, targets, quantiles, message):
    with pytest.raises(Exception, match=message):
        quantile_loss_batch(predictions, targets, quantiles)


def test_jsonable_records_contain_required_fields():
    result = quantile_loss_batch([[0.2], [0.8]], [0.0, 1.0], [0.5],
                                  sample_ids=["s0", "s1"])
    payload = result.to_jsonable()
    assert payload["schema"] == "quantile-loss-result-v1"
    assert payload["next_update_id"] == 2
    record = payload["records"][0]
    assert {
        "update_id",
        "sample_id",
        "quantile",
        "prediction",
        "direction_state",
        "loss",
        "gradient",
    }.issubset(record)
    assert record["direction_state"] in {
        "prediction_below_target",
        "boundary",
        "prediction_above_target",
    }
