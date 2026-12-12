"""Independent 80-digit reference for accuracy acceptance."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any, Sequence

import numpy as np

from .core import _prepare_inputs, _validate_parameters
from .result import (
    DENOMINATOR_DEGENERATE,
    DENOMINATOR_EMPTY_SUPPORT,
    DENOMINATOR_EMPTY_TARGET,
    DENOMINATOR_NO_VALID,
    DENOMINATOR_NONEMPTY,
    DiceResult,
)


def _decimal(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def _status(
    valid_count: int,
    target_sum: Decimal,
    prediction_sum: Decimal,
    adjusted: Decimal,
) -> str:
    if valid_count == 0:
        return DENOMINATOR_NO_VALID
    if target_sum == 0:
        return (
            DENOMINATOR_EMPTY_SUPPORT
            if prediction_sum == 0
            else DENOMINATOR_EMPTY_TARGET
        )
    if adjusted == 0:
        return DENOMINATOR_DEGENERATE
    return DENOMINATOR_NONEMPTY


def high_precision_dice_reference(
    predictions: Any,
    targets: Any,
    *,
    image_ids: Sequence[Any] | None = None,
    valid: Any | None = None,
    ignore_index: float | int | None = None,
    smooth: float = 1.0,
    from_logits: bool = False,
    empty_target_policy: str = "zero",
    precision: int = 80,
) -> DiceResult:
    """Reduce each image using Decimal rather than binary float accumulation."""

    smooth_value, _ = _validate_parameters(
        smooth, 65_536, empty_target_policy
    )
    pred, target, validity, ids, _ = _prepare_inputs(
        predictions, targets, valid, ignore_index, image_ids, from_logits
    )
    batch = pred.shape[0]
    if batch == 0:
        return DiceResult(
            losses=np.empty(0),
            gradients=np.empty(pred.shape),
            valid_pixels=np.empty(0, dtype=np.int64),
            denominator_status=(),
            denominators=np.empty(0),
            numerators=np.empty(0),
            prediction_sums=np.empty(0),
            target_sums=np.empty(0),
            intersections=np.empty(0),
            image_ids=(),
            smooth=smooth_value,
            stats={"strategy": "decimal_reference", "precision": precision},
        )

    losses = np.zeros(batch, dtype=np.float64)
    gradients = np.zeros(pred.shape, dtype=np.float64)
    counts = np.zeros(batch, dtype=np.int64)
    denominators = np.zeros(batch, dtype=np.float64)
    numerators = np.zeros(batch, dtype=np.float64)
    pred_sums = np.zeros(batch, dtype=np.float64)
    target_sums = np.zeros(batch, dtype=np.float64)
    intersections = np.zeros(batch, dtype=np.float64)
    statuses: list[str] = []
    exact_losses: list[Decimal] = []

    with localcontext() as context:
        context.prec = int(precision)
        exact_smooth = _decimal(smooth_value)
        for index in range(batch):
            flat_pred = pred[index].reshape(-1)
            flat_target = target[index].reshape(-1)
            flat_valid = (
                validity[index].reshape(-1) if validity is not None else None
            )
            intersection = Decimal(0)
            prediction_sum = Decimal(0)
            target_sum = Decimal(0)
            count = 0
            probabilities: list[Decimal] = []
            valid_decimals: list[Decimal] = []

            for pixel, (raw_pred, raw_target) in enumerate(
                zip(flat_pred, flat_target)
            ):
                if flat_valid is not None and not bool(flat_valid[pixel]):
                    continue
                count += 1
                target_value = _decimal(raw_target)
                if from_logits:
                    logit = _decimal(raw_pred)
                    probability = Decimal(1) / (Decimal(1) + (-logit).exp())
                    probabilities.append(probability)
                else:
                    probability = _decimal(raw_pred)
                valid_decimals.append(target_value)
                intersection += probability * target_value
                prediction_sum += probability
                target_sum += target_value

            numerator = Decimal(2) * intersection
            denominator = prediction_sum + target_sum
            adjusted = denominator + exact_smooth
            active = count > 0 and adjusted > 0
            if empty_target_policy == "zero" and target_sum == 0:
                active = False
            if active:
                loss = (denominator - numerator) / adjusted
                a = Decimal(2) / adjusted
                b = (numerator + exact_smooth) / (adjusted * adjusted)
            else:
                loss = Decimal(0)
                a = Decimal(0)
                b = Decimal(0)

            pixel_cursor = 0
            flat_gradient = gradients[index].reshape(-1)
            for pixel in range(flat_pred.size):
                if flat_valid is not None and not bool(flat_valid[pixel]):
                    continue
                grad = b - a * valid_decimals[pixel_cursor]
                if from_logits:
                    probability = probabilities[pixel_cursor]
                    grad *= probability * (Decimal(1) - probability)
                flat_gradient[pixel] = float(grad)
                pixel_cursor += 1

            losses[index] = float(loss)
            exact_losses.append(loss)
            counts[index] = count
            denominators[index] = float(denominator)
            numerators[index] = float(numerator)
            pred_sums[index] = float(prediction_sum)
            target_sums[index] = float(target_sum)
            intersections[index] = float(intersection)
            statuses.append(
                _status(count, target_sum, prediction_sum, adjusted)
            )

    return DiceResult(
        losses=losses,
        gradients=gradients,
        valid_pixels=counts,
        denominator_status=tuple(statuses),
        denominators=denominators,
        numerators=numerators,
        prediction_sums=pred_sums,
        target_sums=target_sums,
        intersections=intersections,
        image_ids=ids,
        smooth=smooth_value,
        stats={
            "strategy": "decimal_reference",
            "precision": precision,
            "exact_losses": [str(value) for value in exact_losses],
        },
    )
