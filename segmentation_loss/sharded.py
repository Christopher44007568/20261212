"""Order-independent sharded Dice accumulation with pixel-level identity."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import dice_loss
from .errors import (
    DuplicatePixelError,
    ImageIdentityError,
    IncompleteImageError,
    NonFiniteValueError,
    ShapeMismatchError,
)
from .result import DiceResult


@dataclass(frozen=True, slots=True)
class ImageFragment:
    image_id: str
    shape: tuple[int, ...]
    pixel_indices: Sequence[int]
    predictions: Sequence[float]
    targets: Sequence[float]
    valid: Sequence[bool] | None = None
    order: int | None = None
    fragment_id: str | None = None


@dataclass(frozen=True, slots=True)
class DiceShard:
    shard_id: str
    images: Sequence[ImageFragment]
    node_id: str | None = None
    sequence: int | None = None


def _read(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _image_fragment(item: Any) -> ImageFragment:
    if isinstance(item, ImageFragment):
        return item
    image_id = _read(item, "image_id")
    shape = _read(item, "shape", _read(item, "image_shape"))
    indices = _read(
        item, "pixel_indices", _read(item, "indices", _read(item, "pixels"))
    )
    predictions = _read(item, "predictions", _read(item, "prediction"))
    targets = _read(
        item, "targets", _read(item, "target", _read(item, "target_mask"))
    )
    mask_value = _read(item, "mask")
    if targets is None and mask_value is not None:
        targets = mask_value
        mask_value = None
    if image_id is None or shape is None or indices is None:
        raise ImageIdentityError(
            "each image fragment needs image_id, shape, and pixel_indices"
        )
    if predictions is None or targets is None:
        raise ShapeMismatchError("each image fragment needs predictions and targets")
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    return ImageFragment(
        image_id=str(image_id),
        shape=tuple(int(value) for value in shape),
        pixel_indices=tuple(int(value) for value in indices),
        predictions=predictions,
        targets=targets,
        valid=_read(item, "valid", mask_value),
        order=_read(item, "order", _read(item, "image_order")),
        fragment_id=_read(item, "fragment_id"),
    )


def _flatten_fragments(items: Iterable[Any]) -> list[ImageFragment]:
    fragments: list[ImageFragment] = []
    for item in items:
        nested = _read(
            item, "images", _read(item, "fragments", _read(item, "records"))
        )
        if nested is not None:
            fragments.extend(_image_fragment(child) for child in nested)
        else:
            fragments.append(_image_fragment(item))
    return fragments


def _ordered_groups(
    fragments: Sequence[ImageFragment],
) -> list[tuple[str, list[ImageFragment]]]:
    groups: dict[str, list[ImageFragment]] = {}
    for fragment in fragments:
        if not fragment.image_id:
            raise ImageIdentityError("image identity must not be empty")
        groups.setdefault(fragment.image_id, []).append(fragment)

    orders: dict[str, int | None] = {}
    for image_id, pieces in groups.items():
        present = {piece.order for piece in pieces if piece.order is not None}
        if len(present) > 1:
            raise ImageIdentityError(
                f"image {image_id!r} declares conflicting order values {sorted(present)}"
            )
        orders[image_id] = next(iter(present)) if present else None

    explicit = [order for order in orders.values() if order is not None]
    if explicit and len(explicit) != len(orders):
        raise ImageIdentityError(
            "provide image order for every image, or omit it for every image"
        )
    if explicit:
        if len(set(explicit)) != len(explicit):
            raise ImageIdentityError("image order values must be unique")
        ordered_ids = sorted(groups, key=lambda image_id: (orders[image_id], image_id))
    else:
        ordered_ids = sorted(groups)
    return [(image_id, groups[image_id]) for image_id in ordered_ids]


def _spatial_shape(fragments: Sequence[ImageFragment], image_id: str) -> tuple[int, ...]:
    shapes = {tuple(piece.shape) for piece in fragments}
    if len(shapes) != 1:
        raise ImageIdentityError(
            f"image {image_id!r} declares conflicting shapes {sorted(shapes)}"
        )
    shape = next(iter(shapes))
    if not shape or any(dimension < 0 for dimension in shape):
        raise ShapeMismatchError(f"image {image_id!r} has invalid shape {shape}")
    return shape


def _assemble_image(
    fragments: Sequence[ImageFragment],
    image_id: str,
    shape: tuple[int, ...],
    require_complete: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int]:
    size = int(np.prod(shape, dtype=np.int64))
    predictions = np.zeros(size, dtype=np.float64)
    targets = np.zeros(size, dtype=np.float64)
    validity = np.zeros(size, dtype=bool)
    seen = np.zeros(size, dtype=bool)
    any_validity = any(piece.valid is not None for piece in fragments)
    duplicate_count = 0
    payload_bytes = 0

    for fragment in fragments:
        indices = np.asarray(fragment.pixel_indices, dtype=np.int64)
        pred_values = np.asarray(fragment.predictions, dtype=np.float64)
        target_values = np.asarray(fragment.targets, dtype=np.float64)
        if indices.ndim != 1:
            raise ShapeMismatchError("pixel_indices must be one-dimensional")
        if pred_values.shape != indices.shape or target_values.shape != indices.shape:
            raise ShapeMismatchError(
                f"image {image_id!r} fragment {fragment.fragment_id!r} has "
                "mismatched pixel, prediction, and target lengths"
            )
        if np.any(indices < 0) or np.any(indices >= size):
            raise ShapeMismatchError(
                f"image {image_id!r} fragment {fragment.fragment_id!r} "
                "contains a pixel index outside the declared shape"
            )
        if not np.all(np.isfinite(pred_values)) or not np.all(
            np.isfinite(target_values)
        ):
            raise NonFiniteValueError(
                f"image {image_id!r} fragment {fragment.fragment_id!r} "
                "contains NaN or infinity"
            )
        if fragment.valid is None:
            valid_values = np.ones(indices.size, dtype=bool)
        else:
            valid_values = np.asarray(fragment.valid, dtype=bool)
            if valid_values.shape != indices.shape:
                raise ShapeMismatchError(
                    f"image {image_id!r} fragment {fragment.fragment_id!r} "
                    "has a validity mask with the wrong length"
                )
        payload_bytes += pred_values.nbytes + target_values.nbytes
        if fragment.valid is not None:
            payload_bytes += np.asarray(fragment.valid).nbytes

        for pixel, pred_value, target_value, valid_value in zip(
            indices.tolist(),
            pred_values.tolist(),
            target_values.tolist(),
            valid_values.tolist(),
        ):
            if seen[pixel]:
                duplicate_count += 1
                if (
                    predictions[pixel] != pred_value
                    or targets[pixel] != target_value
                    or validity[pixel] != valid_value
                ):
                    raise DuplicatePixelError(
                        f"image {image_id!r} pixel {pixel} has conflicting "
                        "duplicated payloads"
                    )
                continue
            seen[pixel] = True
            predictions[pixel] = pred_value
            targets[pixel] = target_value
            validity[pixel] = valid_value

    if require_complete and not np.all(seen):
        missing = int(size - np.count_nonzero(seen))
        raise IncompleteImageError(
            f"image {image_id!r} is missing {missing} of {size} pixels"
        )
    if not any_validity:
        return predictions, targets, None, duplicate_count, payload_bytes
    return predictions, targets, validity, duplicate_count, payload_bytes


def dice_loss_sharded(
    items: Iterable[Any] | Mapping[str, Any],
    *,
    smooth: float = 1.0,
    from_logits: bool = False,
    empty_target_policy: str = "zero",
    ignore_index: float | int | None = None,
    require_complete: bool = True,
    empty_shape: Sequence[int] | None = None,
) -> DiceResult:
    """Merge shuffled shards and compute the same per-image Dice contract.

    Canonical image order comes from ``order`` when supplied and from
    ``image_id`` otherwise.  Shard arrival, node order, and input list order are
    never used for identity.  Exact duplicate coordinates are counted once;
    conflicting duplicates raise :class:`DuplicatePixelError`.
    """

    if isinstance(items, Mapping):
        raw_items = [items]
    else:
        raw_items = list(items)
    fragments = _flatten_fragments(raw_items)
    groups = _ordered_groups(fragments)

    if not groups:
        if empty_shape is None:
            raise ShapeMismatchError(
                "empty sharded input needs empty_shape to define gradients"
            )
        if isinstance(empty_shape, (int, np.integer)):
            empty_shape = (int(empty_shape),)
        shape = tuple(int(value) for value in empty_shape)
        return dice_loss(
            np.zeros((0, *shape)),
            np.zeros((0, *shape)),
            smooth=smooth,
            from_logits=from_logits,
            empty_target_policy=empty_target_policy,
        )

    shapes = [_spatial_shape(pieces, image_id) for image_id, pieces in groups]
    if len(set(shapes)) != 1:
        raise ImageIdentityError("all images in one result must share a spatial shape")
    shape = shapes[0]
    batch = len(groups)
    gradients = np.empty((batch, *shape), dtype=np.float64)
    losses = np.zeros(batch, dtype=np.float64)
    counts = np.zeros(batch, dtype=np.int64)
    denominators = np.zeros(batch, dtype=np.float64)
    numerators = np.zeros(batch, dtype=np.float64)
    pred_sums = np.zeros(batch, dtype=np.float64)
    target_sums = np.zeros(batch, dtype=np.float64)
    intersections = np.zeros(batch, dtype=np.float64)
    ids: list[str] = []
    statuses: list[str] = []
    duplicate_count = 0
    payload_bytes = 0
    size = int(np.prod(shape, dtype=np.int64))
    chunk_elements = max(1, size // 8)

    for index, (image_id, pieces) in enumerate(groups):
        (pred_values, target_values, validity, duplicates, inner_bytes) = (
            _assemble_image(pieces, image_id, shape, require_complete)
        )
        duplicate_count += duplicates
        payload_bytes += inner_bytes
        one = dice_loss(
            pred_values.reshape((1, *shape)),
            target_values.reshape((1, *shape)),
            image_ids=[image_id],
            valid=(
                validity.reshape((1, *shape)) if validity is not None else None
            ),
            ignore_index=ignore_index,
            smooth=smooth,
            from_logits=from_logits,
            empty_target_policy=empty_target_policy,
            chunk_elements=chunk_elements,
        )
        ids.append(image_id)
        gradients[index] = one.gradients[0]
        losses[index] = one.losses[0]
        counts[index] = one.valid_pixels[0]
        denominators[index] = one.denominators[0]
        numerators[index] = one.numerators[0]
        pred_sums[index] = one.prediction_sums[0]
        target_sums[index] = one.target_sums[0]
        intersections[index] = one.intersections[0]
        statuses.append(one.denominator_status[0])

    # Per image: float64 prediction + target + seen + validity = 18 * size.
    # The bounded Dice chunk buffer adds at most one more size worth of bytes.
    scratch_bytes = 19 * size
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
        image_ids=tuple(ids),
        smooth=float(smooth),
        stats={
            "strategy": "sharded_identity_merge",
            "image_count": batch,
            "fragment_count": len(fragments),
            "duplicate_pixels_deduplicated": duplicate_count,
            "input_bytes": int(payload_bytes),
            "estimated_scratch_bytes": int(scratch_bytes),
            "temporary_ratio": (
                float(scratch_bytes) / payload_bytes if payload_bytes else 0.0
            ),
            "identity_checked": True,
            "complete_coverage_required": require_complete,
        },
    )
