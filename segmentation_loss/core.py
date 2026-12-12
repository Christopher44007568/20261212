"""Dense per-image soft Dice loss with segmented reductions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ._env import ensure_numpy

ensure_numpy()

import numpy as np

from .errors import (
    ImageIdentityError,
    NonFiniteValueError,
    SegmentationLossError,
    ShapeMismatchError,
)
from .result import (
    DENOMINATOR_DEGENERATE,
    DENOMINATOR_EMPTY_SUPPORT,
    DENOMINATOR_EMPTY_TARGET,
    DENOMINATOR_NO_VALID,
    DENOMINATOR_NONEMPTY,
    DiceResult,
)


DEFAULT_CHUNK_ELEMENTS = 65_536


def _as_numeric_array(values: Any, name: str) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy") and not isinstance(values, np.ndarray):
        values = values.numpy()
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ShapeMismatchError(f"{name} must be a rectangular numeric array") from exc
    if (
        not np.issubdtype(array.dtype, np.bool_)
        and not np.issubdtype(array.dtype, np.number)
    ) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise ShapeMismatchError(f"{name} must contain real numeric values")
    if not np.all(np.isfinite(array)):
        raise NonFiniteValueError(f"{name} contains NaN or infinity")
    return array


def _as_valid_array(values: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ShapeMismatchError(
            f"valid shape {array.shape} does not match image shape {shape}"
        )
    return array.astype(bool, copy=False)


def _normalize_image_ids(image_ids: Sequence[Any] | None, count: int) -> tuple[str, ...]:
    if image_ids is None:
        return tuple(f"image-{index:06d}" for index in range(count))
    normalized = tuple(str(item) for item in image_ids)
    if len(normalized) != count:
        raise ImageIdentityError(
            f"image_ids has {len(normalized)} entries but batch contains {count} images"
        )
    if any(not item for item in normalized):
        raise ImageIdentityError("image identity must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ImageIdentityError("dense batch image identities must be unique")
    return normalized


def _prepare_inputs(
    predictions: Any,
    targets: Any,
    valid: Any | None,
    ignore_index: float | int | None,
    image_ids: Sequence[Any] | None,
    from_logits: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[str, ...], bool]:
    pred = _as_numeric_array(predictions, "predictions")
    target = _as_numeric_array(targets, "targets")
    if pred.ndim < 2:
        raise ShapeMismatchError("predictions must have shape (batch, spatial...)")
    if pred.shape != target.shape:
        raise ShapeMismatchError(
            f"predictions shape {pred.shape} does not match targets shape {target.shape}"
        )
    if pred.shape[0] == 0:
        return pred, target, None, (), False

    batch = pred.shape[0]
    ids = _normalize_image_ids(image_ids, batch)
    validity = _as_valid_array(valid, pred.shape) if valid is not None else None
    ignored = False
    if ignore_index is not None:
        ignored_mask = target == float(ignore_index)
        ignored = bool(np.any(ignored_mask))
        keep = ~ignored_mask
        validity = keep if validity is None else validity & keep

    if not from_logits:
        tolerance = 8.0 * np.finfo(np.float64).eps
        if np.any(pred < -tolerance) or np.any(pred > 1.0 + tolerance):
            raise SegmentationLossError(
                "predictions must be probabilities in [0, 1] unless from_logits=True"
            )
    if validity is None:
        checked_target = target
    else:
        checked_target = target[validity]
    if checked_target.size and (
        np.any(checked_target < 0.0) or np.any(checked_target > 1.0)
    ):
        raise SegmentationLossError("valid target values must lie in [0, 1]")
    return pred, target, validity, ids, ignored


def _validate_parameters(
    smooth: float,
    chunk_elements: int,
    empty_target_policy: str,
) -> tuple[float, int]:
    smooth_value = float(smooth)
    if not math.isfinite(smooth_value) or smooth_value < 0.0:
        raise SegmentationLossError("smooth must be a finite non-negative number")
    if isinstance(chunk_elements, bool) or int(chunk_elements) <= 0:
        raise SegmentationLossError("chunk_elements must be a positive integer")
    if empty_target_policy not in {"zero", "smooth"}:
        raise SegmentationLossError(
            "empty_target_policy must be either 'zero' or 'smooth'"
        )
    return smooth_value, int(chunk_elements)


def _resolve_primary_inputs(
    predictions: Any | None,
    targets: Any | None,
    prediction: Any | None,
    pred: Any | None,
    target: Any | None,
    mask: Any | None,
    valid: Any | None,
) -> tuple[Any, Any, Any | None]:
    prediction_aliases = [item for item in (prediction, pred) if item is not None]
    if predictions is None:
        if len(prediction_aliases) != 1:
            raise ShapeMismatchError("provide predictions exactly once")
        predictions = prediction_aliases[0]
    elif prediction_aliases:
        raise ShapeMismatchError("pass predictions or prediction/pred, not both")

    if targets is None:
        if target is not None:
            targets = target
        elif mask is not None:
            targets = mask
            mask = None
    elif target is not None:
        raise ShapeMismatchError("pass targets or target, not both")
    if targets is None:
        raise ShapeMismatchError("provide targets exactly once")

    if valid is not None and mask is not None:
        raise SegmentationLossError("pass either valid or mask, not both")
    if mask is not None:
        valid = mask
    return predictions, targets, valid


def _empty_result(
    shape: tuple[int, ...],
    smooth: float,
    stats: dict[str, Any],
) -> DiceResult:
    empty = np.empty(shape, dtype=np.float64)
    return DiceResult(
        losses=np.empty(0, dtype=np.float64),
        gradients=empty,
        valid_pixels=np.empty(0, dtype=np.int64),
        denominator_status=(),
        denominators=np.empty(0, dtype=np.float64),
        numerators=np.empty(0, dtype=np.float64),
        prediction_sums=np.empty(0, dtype=np.float64),
        target_sums=np.empty(0, dtype=np.float64),
        intersections=np.empty(0, dtype=np.float64),
        image_ids=(),
        smooth=smooth,
        stats=stats,
    )


def _sigmoid(values: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    if out is None:
        out = np.empty_like(values)
    np.negative(values, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out


def dice_loss(
    predictions: Any | None = None,
    targets: Any | None = None,
    *,
    prediction: Any | None = None,
    pred: Any | None = None,
    target: Any | None = None,
    image_ids: Sequence[Any] | None = None,
    valid: Any | None = None,
    mask: Any | None = None,
    ignore_index: float | int | None = None,
    smooth: float = 1.0,
    from_logits: bool = False,
    logits: bool | None = None,
    epsilon: float | None = None,
    empty_target_policy: str = "zero",
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> DiceResult:
    """Compute independent soft Dice loss for every image in a dense batch.

    The reduction is segmented by image.  No denominator, sum, or status is
    shared with a neighbouring image, even when another image in the batch has
    only one foreground pixel.
    """

    predictions, targets, valid = _resolve_primary_inputs(
        predictions, targets, prediction, pred, target, mask, valid
    )
    if logits is not None:
        from_logits = bool(logits)
    if epsilon is not None:
        smooth = epsilon
    smooth_value, chunk_size = _validate_parameters(
        smooth, chunk_elements, empty_target_policy
    )
    pred, target, validity, ids, ignored = _prepare_inputs(
        predictions, targets, valid, ignore_index, image_ids, from_logits
    )
    batch = pred.shape[0]
    input_bytes = pred.nbytes + target.nbytes
    if validity is not None and valid is not None:
        input_bytes += np.asarray(valid).nbytes
    if batch == 0:
        return _empty_result(
            pred.shape,
            smooth_value,
            {"strategy": "segmented_chunked", "input_bytes": input_bytes},
        )

    flat_pred = pred.reshape(batch, -1)
    flat_target = target.reshape(batch, -1)
    pred_layout_copy = not np.shares_memory(flat_pred, pred)
    target_layout_copy = not np.shares_memory(flat_target, target)
    spatial = flat_pred.shape[1]
    flat_valid = validity.reshape(batch, -1) if validity is not None else None
    if flat_valid is None:
        valid_counts = np.full(batch, spatial, dtype=np.int64)
    else:
        valid_counts = np.sum(flat_valid, axis=1, dtype=np.int64)

    intersection_sum = np.zeros(batch, dtype=np.float64)
    prediction_sum = np.zeros(batch, dtype=np.float64)
    target_sum = np.zeros(batch, dtype=np.float64)
    chunk_pixels = max(1, min(spatial, chunk_size // max(1, batch)))
    needs_pred_cast = pred.dtype != np.dtype(np.float64)
    needs_target_cast = target.dtype != np.dtype(np.float64)
    if needs_pred_cast or needs_target_cast or pred_layout_copy or target_layout_copy:
        chunk_pixels = max(1, min(chunk_pixels, max(1, spatial // 8)))
    buffer = np.empty((batch, chunk_pixels), dtype=np.float64)
    pred64_buffer = (
        np.empty((batch, chunk_pixels), dtype=np.float64)
        if needs_pred_cast
        else None
    )
    target64_buffer = (
        np.empty((batch, chunk_pixels), dtype=np.float64)
        if needs_target_cast
        else None
    )
    sigmoid_buffer = (
        np.empty((batch, chunk_pixels), dtype=np.float64)
        if from_logits
        else None
    )

    for start in range(0, spatial, chunk_pixels):
        stop = min(spatial, start + chunk_pixels)
        width = stop - start
        pred_chunk = flat_pred[:, start:stop]
        target_chunk = flat_target[:, start:stop]
        if needs_pred_cast:
            assert pred64_buffer is not None
            chunk_pred64 = pred64_buffer[:, :width]
            np.copyto(chunk_pred64, pred_chunk, casting="unsafe")
            pred_chunk = chunk_pred64
        if needs_target_cast:
            assert target64_buffer is not None
            chunk_target64 = target64_buffer[:, :width]
            np.copyto(chunk_target64, target_chunk, casting="unsafe")
            target_chunk = chunk_target64
        valid_chunk = (
            flat_valid[:, start:stop] if flat_valid is not None else None
        )
        if from_logits:
            assert sigmoid_buffer is not None
            pred_chunk = _sigmoid(pred_chunk, sigmoid_buffer[:, :width])
        if valid_chunk is None:
            np.multiply(pred_chunk, target_chunk, out=buffer[:, :width])
            intersection_sum += np.sum(buffer[:, :width], axis=1)
            prediction_sum += np.sum(pred_chunk, axis=1)
            target_sum += np.sum(target_chunk, axis=1)
        else:
            np.multiply(pred_chunk, target_chunk, out=buffer[:, :width])
            buffer[:, :width] *= valid_chunk
            intersection_sum += np.sum(buffer[:, :width], axis=1)
            np.multiply(pred_chunk, valid_chunk, out=buffer[:, :width])
            prediction_sum += np.sum(buffer[:, :width], axis=1)
            np.multiply(target_chunk, valid_chunk, out=buffer[:, :width])
            target_sum += np.sum(buffer[:, :width], axis=1)

    numerators = 2.0 * intersection_sum
    denominators = prediction_sum + target_sum
    adjusted = denominators + smooth_value
    active = valid_counts > 0
    if empty_target_policy == "zero":
        active &= target_sum > 0.0
    active &= adjusted > 0.0

    losses = np.zeros(batch, dtype=np.float64)
    np.divide(
        denominators - numerators,
        adjusted,
        out=losses,
        where=active,
    )

    statuses: list[str] = []
    for index in range(batch):
        if valid_counts[index] == 0:
            status = DENOMINATOR_NO_VALID
        elif target_sum[index] == 0.0:
            status = (
                DENOMINATOR_EMPTY_SUPPORT
                if prediction_sum[index] == 0.0
                else DENOMINATOR_EMPTY_TARGET
            )
        elif adjusted[index] == 0.0:
            status = DENOMINATOR_DEGENERATE
        else:
            status = DENOMINATOR_NONEMPTY
        statuses.append(status)

    gradients = np.zeros(pred.shape, dtype=np.float64)
    flat_grad = gradients.reshape(batch, -1)
    a = np.zeros(batch, dtype=np.float64)
    b = np.zeros(batch, dtype=np.float64)
    np.divide(2.0, adjusted, out=a, where=active)
    np.divide(numerators + smooth_value, adjusted * adjusted, out=b, where=active)

    for start in range(0, spatial, chunk_pixels):
        stop = min(spatial, start + chunk_pixels)
        width = stop - start
        target_chunk = flat_target[:, start:stop]
        if needs_target_cast:
            assert target64_buffer is not None
            chunk_target64 = target64_buffer[:, :width]
            np.copyto(chunk_target64, target_chunk, casting="unsafe")
            target_chunk = chunk_target64
        valid_chunk = (
            flat_valid[:, start:stop] if flat_valid is not None else None
        )
        scratch = buffer[:, :width]
        np.multiply(target_chunk, a[:, None], out=scratch)
        grad_chunk = flat_grad[:, start:stop]
        np.subtract(b[:, None], scratch, out=grad_chunk)
        if from_logits:
            assert sigmoid_buffer is not None
            raw_pred = flat_pred[:, start:stop]
            if needs_pred_cast:
                assert pred64_buffer is not None
                chunk_pred64 = pred64_buffer[:, :width]
                np.copyto(chunk_pred64, raw_pred, casting="unsafe")
                raw_pred = chunk_pred64
            pred_chunk = _sigmoid(
                raw_pred, sigmoid_buffer[:, :width]
            )
            np.subtract(1.0, pred_chunk, out=scratch)
            np.multiply(pred_chunk, scratch, out=scratch)
            grad_chunk *= scratch
        if valid_chunk is not None:
            grad_chunk *= valid_chunk
        grad_chunk[~active] = 0.0

    cast_bytes = batch * chunk_pixels * (
        (8 if needs_pred_cast else 0) + (8 if needs_target_cast else 0)
    )
    layout_copy_bytes = (
        pred.nbytes if pred_layout_copy else 0
    ) + (target.nbytes if target_layout_copy else 0)
    scratch_bytes = (
        batch * chunk_pixels * (16 if from_logits else 8) + cast_bytes
        + layout_copy_bytes
    )
    if validity is not None and ignored:
        scratch_bytes += validity.nbytes
    stats = {
        "strategy": "segmented_chunked",
        "image_count": batch,
        "spatial_size": spatial,
        "chunk_pixels": chunk_pixels,
        "passes": 2,
        "input_bytes": int(input_bytes),
        "estimated_scratch_bytes": int(scratch_bytes),
        "accumulator_bytes": int(6 * batch * 8),
        "cast_scratch_bytes": int(cast_bytes),
        "layout_copy_bytes": int(layout_copy_bytes),
        "identity_checked": True,
        "duplicate_policy": "dense coordinates are inherently unique",
        "validity_explicit": validity is not None,
        "from_logits": from_logits,
    }
    return DiceResult(
        losses=losses,
        gradients=gradients,
        valid_pixels=valid_counts,
        denominator_status=tuple(statuses),
        denominators=denominators,
        numerators=numerators,
        prediction_sums=prediction_sum,
        target_sums=target_sum,
        intersections=intersection_sum,
        image_ids=ids,
        smooth=smooth_value,
        stats=stats,
    )


def dice_loss_per_image(
    predictions: Any | None = None,
    targets: Any | None = None,
    *,
    prediction: Any | None = None,
    pred: Any | None = None,
    target: Any | None = None,
    image_ids: Sequence[Any] | None = None,
    valid: Any | None = None,
    mask: Any | None = None,
    ignore_index: float | int | None = None,
    smooth: float = 1.0,
    from_logits: bool = False,
    logits: bool | None = None,
    epsilon: float | None = None,
    empty_target_policy: str = "zero",
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> DiceResult:
    """Sequential per-image path used as the throughput baseline and oracle."""

    predictions, targets, valid = _resolve_primary_inputs(
        predictions, targets, prediction, pred, target, mask, valid
    )
    if logits is not None:
        from_logits = bool(logits)
    if epsilon is not None:
        smooth = epsilon
    pred, target, validity, ids, _ = _prepare_inputs(
        predictions, targets, valid, ignore_index, image_ids, from_logits
    )
    if pred.shape[0] == 0:
        return dice_loss(
            pred,
            target,
            valid=validity,
            smooth=smooth,
            from_logits=from_logits,
            empty_target_policy=empty_target_policy,
            chunk_elements=chunk_elements,
        )

    pieces: list[DiceResult] = []
    for index, image_id in enumerate(ids):
        one_valid = validity[index : index + 1] if validity is not None else None
        pieces.append(
            dice_loss(
                pred[index : index + 1],
                target[index : index + 1],
                image_ids=[image_id],
                valid=one_valid,
                smooth=smooth,
                from_logits=from_logits,
                empty_target_policy=empty_target_policy,
                chunk_elements=chunk_elements,
            )
        )

    result = DiceResult(
        losses=np.concatenate([piece.losses for piece in pieces]),
        gradients=np.concatenate([piece.gradients for piece in pieces], axis=0),
        valid_pixels=np.concatenate([piece.valid_pixels for piece in pieces]),
        denominator_status=tuple(
            status for piece in pieces for status in piece.denominator_status
        ),
        denominators=np.concatenate([piece.denominators for piece in pieces]),
        numerators=np.concatenate([piece.numerators for piece in pieces]),
        prediction_sums=np.concatenate(
            [piece.prediction_sums for piece in pieces]
        ),
        target_sums=np.concatenate([piece.target_sums for piece in pieces]),
        intersections=np.concatenate([piece.intersections for piece in pieces]),
        image_ids=ids,
        smooth=float(smooth),
        stats={
            "strategy": "per_image_loop",
            "image_count": pred.shape[0],
            "input_bytes": int(pred.nbytes + target.nbytes),
            "estimated_scratch_bytes": int(8 * int(np.prod(pred.shape[1:]))),
            "identity_checked": True,
        },
    )
    return result


dice_loss_batch = dice_loss
soft_dice_loss = dice_loss
per_image_dice_loss = dice_loss


class PerImageDiceLoss:
    """Reusable callable wrapper around :func:`dice_loss`."""

    def __init__(
        self,
        *,
        smooth: float = 1.0,
        from_logits: bool = False,
        empty_target_policy: str = "zero",
        chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    ) -> None:
        self.smooth = float(smooth)
        self.from_logits = bool(from_logits)
        self.empty_target_policy = str(empty_target_policy)
        self.chunk_elements = int(chunk_elements)

    def __call__(
        self,
        predictions: Any,
        targets: Any,
        **kwargs: Any,
    ) -> DiceResult:
        return dice_loss(
            predictions,
            targets,
            smooth=kwargs.pop("smooth", self.smooth),
            from_logits=kwargs.pop("from_logits", self.from_logits),
            empty_target_policy=kwargs.pop(
                "empty_target_policy", self.empty_target_policy
            ),
            chunk_elements=kwargs.pop("chunk_elements", self.chunk_elements),
            **kwargs,
        )


DiceLoss = PerImageDiceLoss
