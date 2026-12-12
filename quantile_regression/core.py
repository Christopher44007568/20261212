"""Vectorized quantile pinball-loss kernel and high-precision references.

The primary matrix layout is ``predictions[i, j]`` for sample ``i`` and
quantile ``quantiles[j]``.  Targets are normally one value per sample with
shape ``(N,)``; a ``(N, Q)`` target matrix is also accepted when every
quantile has its own target.

Residuals are defined as ``r = target - prediction``.  Therefore:

* ``r > 0`` means the prediction is below the target and the derivative with
  respect to the prediction is ``-tau``;
* ``r < 0`` means the prediction is above the target and the derivative is
  ``1 - tau``;
* ``r == 0`` is a boundary cell.  The default policy uses the valid
  subgradient ``0``.  ``left`` and ``right`` select the one-sided derivatives
  used by common ``np.where`` formulations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from typing import Any, Sequence

from ._env import ensure_external_site

ensure_external_site()

import numpy as np

from .errors import QuantileValidationError

RESULT_SCHEMA = "quantile-loss-result-v1"

DIRECTION_BELOW_TARGET = -1
DIRECTION_BOUNDARY = 0
DIRECTION_ABOVE_TARGET = 1

DIRECTION_STATE_LABELS = {
    DIRECTION_BELOW_TARGET: "prediction_below_target",
    DIRECTION_BOUNDARY: "boundary",
    DIRECTION_ABOVE_TARGET: "prediction_above_target",
}

BOUNDARY_POLICIES = ("zero", "left", "right")
DEFAULT_BLOCK_CELLS = 16_384


@dataclass
class QuantileLossResult:
    """All per-cell outputs for one quantile-loss batch."""

    quantiles: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    residuals: np.ndarray
    direction_states: np.ndarray
    loss_terms: np.ndarray
    gradients: np.ndarray
    update_ids: np.ndarray
    loss: float
    total_loss: float
    loss_by_quantile: np.ndarray
    loss_by_sample: np.ndarray
    gradient_sum_by_quantile: np.ndarray
    gradient_mean_by_quantile: np.ndarray
    direction_counts: dict[str, int]
    boundary_count: int
    cell_count: int
    start_update_id: int
    boundary_policy: str
    block_cells: int
    estimated_scratch_bytes: int
    input_bytes: int
    sample_ids: list[str] | None = None

    @property
    def gradients_by_quantile(self) -> np.ndarray:
        """Mean prediction gradient for each quantile column."""
        return self.gradient_mean_by_quantile

    def records(self) -> list[dict[str, Any]]:
        """Return one stable record for every sample-quantile cell."""
        n, q_count = self.predictions.shape
        records: list[dict[str, Any]] = []
        for i in range(n):
            sample_id = (
                self.sample_ids[i]
                if self.sample_ids is not None
                else str(i)
            )
            for j in range(q_count):
                if self.targets.ndim == 2:
                    target_value = float(self.targets[i, j])
                else:
                    target_value = float(self.targets[i])
                code = int(self.direction_states[i, j])
                records.append(
                    {
                        "update_id": int(self.update_ids[i, j]),
                        "sample_id": sample_id,
                        "sample_index": i,
                        "quantile_index": j,
                        "quantile": float(self.quantiles[j]),
                        "prediction": float(self.predictions[i, j]),
                        "target": target_value,
                        "residual": float(self.residuals[i, j]),
                        "direction_code": code,
                        "direction_state": DIRECTION_STATE_LABELS[code],
                        "boundary": code == DIRECTION_BOUNDARY,
                        "loss": float(self.loss_terms[i, j]),
                        "gradient": float(self.gradients[i, j]),
                    }
                )
        return records

    def to_jsonable(self) -> dict[str, Any]:
        """Convert the result to JSON-serializable summary and records."""
        return {
            "schema": RESULT_SCHEMA,
            "loss": self.loss,
            "total_loss": self.total_loss,
            "cell_count": self.cell_count,
            "start_update_id": self.start_update_id,
            "next_update_id": int(self.start_update_id + self.cell_count),
            "boundary_policy": self.boundary_policy,
            "boundary_count": self.boundary_count,
            "direction_counts": self.direction_counts,
            "quantiles": self.quantiles.tolist(),
            "loss_by_quantile": self.loss_by_quantile.tolist(),
            "loss_by_sample": self.loss_by_sample.tolist(),
            "gradient_sum_by_quantile": self.gradient_sum_by_quantile.tolist(),
            "gradient_mean_by_quantile": self.gradient_mean_by_quantile.tolist(),
            "input_bytes": self.input_bytes,
            "estimated_scratch_bytes": self.estimated_scratch_bytes,
            "records": self.records(),
        }


def _finite_float_array(name: str, value: Any) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QuantileValidationError(f"{name} must be numeric") from exc
    if array.size and not np.all(np.isfinite(array)):
        raise QuantileValidationError(f"{name} contains NaN or infinity")
    return array


def normalize_quantile_inputs(
    predictions: Any,
    targets: Any,
    quantiles: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize the public matrix contract."""
    q = _finite_float_array("quantiles", quantiles)
    if q.ndim == 0:
        q = q.reshape(1)
    if q.ndim != 1:
        raise QuantileValidationError("quantiles must be one-dimensional")
    if q.size == 0:
        raise QuantileValidationError("at least one quantile is required")
    if np.any(q < 0.0) or np.any(q > 1.0):
        raise QuantileValidationError("quantiles must lie in [0, 1]")

    p = _finite_float_array("predictions", predictions)
    t = _finite_float_array("targets", targets)

    if t.ndim == 0:
        t = t.reshape(1)
    if t.ndim not in (1, 2):
        raise QuantileValidationError("targets must have shape (N,) or (N, Q)")

    q_count = int(q.size)
    if t.ndim == 2:
        if t.shape[1] != q_count:
            raise QuantileValidationError(
                "two-dimensional targets must have shape (N, quantile_count)"
            )
        n = int(t.shape[0])
    else:
        n = int(t.size)

    if p.size == 0:
        if n != 0:
            raise QuantileValidationError("predictions are empty but targets are not")
        p = np.empty((0, q_count), dtype=np.float64)
        return p, t, q

    if p.ndim == 1:
        if q_count != 1:
            raise QuantileValidationError(
                "one-dimensional predictions require exactly one quantile"
            )
        if p.size != n:
            raise QuantileValidationError(
                f"prediction/target length mismatch: {p.size} != {n}"
            )
        p = p.reshape(n, 1)
    elif p.ndim == 2:
        if p.shape == (n, q_count):
            pass
        elif t.ndim == 1 and p.shape == (q_count, n):
            p = np.ascontiguousarray(p.T)
        else:
            raise QuantileValidationError(
                "predictions must have shape (N, Q), or (Q, N) when targets are "
                "one-dimensional"
            )
    else:
        raise QuantileValidationError("predictions must be one- or two-dimensional")

    return p, t, q


def _validate_policy(boundary_policy: str) -> str:
    if boundary_policy not in BOUNDARY_POLICIES:
        allowed = ", ".join(BOUNDARY_POLICIES)
        raise QuantileValidationError(
            f"boundary_policy must be one of {allowed}, got {boundary_policy!r}"
        )
    return boundary_policy


def _scalar_cell(
    residual: float,
    quantile: float,
    boundary_policy: str,
) -> tuple[int, float, float]:
    """Scalar pinball cell used by the per-sample reference."""
    if residual > 0.0:
        return (
            DIRECTION_BELOW_TARGET,
            quantile * residual,
            -quantile,
        )
    if residual < 0.0:
        negative_residual = -residual
        return (
            DIRECTION_ABOVE_TARGET,
            (1.0 - quantile) * negative_residual,
            1.0 - quantile,
        )

    if boundary_policy == "left":
        return DIRECTION_BOUNDARY, 0.0, -quantile
    if boundary_policy == "right":
        return DIRECTION_BOUNDARY, 0.0, 1.0 - quantile
    return DIRECTION_BOUNDARY, 0.0, 0.0


def _empty_result(
    q: np.ndarray,
    p: np.ndarray,
    t: np.ndarray,
    *,
    start_update_id: int,
    boundary_policy: str,
    block_cells: int,
    input_bytes: int,
    sample_ids: list[str] | None,
) -> QuantileLossResult:
    q_count = int(q.size)
    empty_f = np.empty((0, q_count), dtype=np.float64)
    empty_i = np.empty((0, q_count), dtype=np.int64)
    empty_dir = np.empty((0, q_count), dtype=np.int8)
    zero_q = np.zeros(q_count, dtype=np.float64)
    return QuantileLossResult(
        quantiles=q,
        predictions=p,
        targets=t,
        residuals=empty_f,
        direction_states=empty_dir,
        loss_terms=empty_f,
        gradients=empty_f,
        update_ids=empty_i,
        loss=0.0,
        total_loss=0.0,
        loss_by_quantile=zero_q.copy(),
        loss_by_sample=np.empty(0, dtype=np.float64),
        gradient_sum_by_quantile=zero_q.copy(),
        gradient_mean_by_quantile=zero_q.copy(),
        direction_counts={label: 0 for label in DIRECTION_STATE_LABELS.values()},
        boundary_count=0,
        cell_count=0,
        start_update_id=int(start_update_id),
        boundary_policy=boundary_policy,
        block_cells=int(block_cells),
        estimated_scratch_bytes=0,
        input_bytes=int(input_bytes),
        sample_ids=sample_ids,
    )


def quantile_loss_batch(
    predictions: Any,
    targets: Any,
    quantiles: Sequence[float] | np.ndarray,
    *,
    sample_ids: Sequence[str] | None = None,
    boundary_policy: str = "zero",
    start_update_id: int = 0,
    block_cells: int = DEFAULT_BLOCK_CELLS,
) -> QuantileLossResult:
    """Compute losses, directions, gradients and canonical update IDs.

    Update IDs use row-major ``(sample, quantile)`` order and start at
    ``start_update_id``.  The kernel tiles both dimensions so its reusable
    scratch buffers stay bounded by ``block_cells``.
    """
    policy = _validate_policy(boundary_policy)
    block_cells = int(block_cells)
    if block_cells < 1:
        raise QuantileValidationError("block_cells must be positive")
    start_update_id = int(start_update_id)
    if start_update_id < 0:
        raise QuantileValidationError("start_update_id must be non-negative")

    p, t, q = normalize_quantile_inputs(predictions, targets, quantiles)
    n, q_count = p.shape
    input_bytes = int(p.nbytes + t.nbytes + q.nbytes)

    # Keep the bounded tile workspace inside the 15% temporary-space contract.
    # The coefficient is a conservative peak for the two residual scratch
    # buffers, one mask and short-lived quantile coefficient arrays.
    memory_budget_cells = max(
        1, int((0.12 * input_bytes) // 33)
    )
    effective_block_cells = min(int(block_cells), memory_budget_cells)

    if sample_ids is None:
        resolved_ids = [str(i) for i in range(n)]
    else:
        resolved_ids = [str(value) for value in sample_ids]
        if len(resolved_ids) != n:
            raise QuantileValidationError(
                f"sample_ids length {len(resolved_ids)} != sample count {n}"
            )

    if n == 0:
        return _empty_result(
            q,
            p,
            t,
            start_update_id=start_update_id,
            boundary_policy=policy,
            block_cells=block_cells,
            input_bytes=input_bytes,
            sample_ids=resolved_ids,
        )

    residuals = np.empty((n, q_count), dtype=np.float64)
    loss_terms = np.empty((n, q_count), dtype=np.float64)
    gradients = np.empty((n, q_count), dtype=np.float64)
    direction_states = np.empty((n, q_count), dtype=np.int8)
    update_ids = np.empty((n, q_count), dtype=np.int64)

    # Reusable bounded scratch.  The two float buffers hold positive and
    # negative residual parts; the bool buffer holds one comparison mask.
    scratch_positive = np.empty(effective_block_cells, dtype=np.float64)
    scratch_negative = np.empty(effective_block_cells, dtype=np.float64)
    scratch_mask = np.empty(effective_block_cells, dtype=bool)

    loss_sum_by_quantile = np.zeros(q_count, dtype=np.float64)
    gradient_sum_by_quantile = np.zeros(q_count, dtype=np.float64)
    loss_parts: list[float] = []
    counts = {
        DIRECTION_BELOW_TARGET: 0,
        DIRECTION_BOUNDARY: 0,
        DIRECTION_ABOVE_TARGET: 0,
    }

    row_block = max(1, min(n, effective_block_cells // max(1, q_count)))

    for row_start in range(0, n, row_block):
        row_stop = min(n, row_start + row_block)
        row_slice = slice(row_start, row_stop)
        block_rows = row_stop - row_start
        q_block = max(1, min(q_count, effective_block_cells // block_rows))

        for q_start in range(0, q_count, q_block):
            q_stop = min(q_count, q_start + q_block)
            q_slice = slice(q_start, q_stop)
            block_q = q_stop - q_start
            tile_size = block_rows * block_q
            tile_shape = (block_rows, block_q)

            positive = scratch_positive[:tile_size].reshape(tile_shape)
            negative = scratch_negative[:tile_size].reshape(tile_shape)
            mask = scratch_mask[:tile_size].reshape(tile_shape)

            residual_tile = residuals[row_slice, q_slice]
            prediction_tile = p[row_slice, q_slice]
            if t.ndim == 1:
                target_tile = t[row_slice, None]
            else:
                target_tile = t[row_slice, q_slice]
            np.subtract(target_tile, prediction_tile, out=residual_tile)

            np.maximum(residual_tile, 0.0, out=positive)
            np.negative(residual_tile, out=negative)
            np.maximum(negative, 0.0, out=negative)

            q_tile = q[q_slice][None, :]
            np.multiply(q_tile, positive, out=positive)
            np.multiply(1.0 - q_tile, negative, out=negative)
            np.add(positive, negative, out=loss_terms[row_slice, q_slice])

            direction_tile = direction_states[row_slice, q_slice]
            direction_tile.fill(DIRECTION_BOUNDARY)
            np.greater(residual_tile, 0.0, out=mask)
            direction_tile[mask] = DIRECTION_BELOW_TARGET
            np.less(residual_tile, 0.0, out=mask)
            direction_tile[mask] = DIRECTION_ABOVE_TARGET

            gradient_tile = gradients[row_slice, q_slice]
            gradient_tile.fill(0.0)
            negative_quantile = -q[q_slice]
            one_minus_quantile = 1.0 - q[q_slice]

            if policy == "zero":
                np.greater(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    negative_quantile[None, :],
                    where=mask,
                )
                np.less(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    one_minus_quantile[None, :],
                    where=mask,
                )
            elif policy == "left":
                np.greater_equal(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    negative_quantile[None, :],
                    where=mask,
                )
                np.less(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    one_minus_quantile[None, :],
                    where=mask,
                )
            else:
                np.greater(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    negative_quantile[None, :],
                    where=mask,
                )
                np.less_equal(residual_tile, 0.0, out=mask)
                np.copyto(
                    gradient_tile,
                    one_minus_quantile[None, :],
                    where=mask,
                )

            row_index = (
                row_start + np.arange(block_rows, dtype=np.int64)[:, None]
            )
            column_index = (
                q_start + np.arange(block_q, dtype=np.int64)[None, :]
            )
            update_ids[row_slice, q_slice] = (
                start_update_id + row_index * q_count + column_index
            )

            loss_tile = loss_terms[row_slice, q_slice]
            gradient_tile_actual = gradients[row_slice, q_slice]
            loss_parts.append(float(np.sum(loss_tile, dtype=np.float64)))
            loss_sum_by_quantile[q_slice] += np.sum(
                loss_tile, axis=0, dtype=np.float64
            )
            gradient_sum_by_quantile[q_slice] += np.sum(
                gradient_tile_actual, axis=0, dtype=np.float64
            )
            for code in counts:
                counts[code] += int(
                    np.count_nonzero(direction_tile == code)
                )

    cell_count = n * q_count
    total_loss = math.fsum(loss_parts)
    loss = total_loss / cell_count
    loss_by_quantile = loss_sum_by_quantile / n
    gradient_mean_by_quantile = gradient_sum_by_quantile / n
    loss_by_sample = np.mean(loss_terms, axis=1, dtype=np.float64)
    direction_counts = {
        DIRECTION_STATE_LABELS[code]: counts[code]
        for code in (
            DIRECTION_BELOW_TARGET,
            DIRECTION_BOUNDARY,
            DIRECTION_ABOVE_TARGET,
        )
    }
    estimated_scratch_bytes = int(
        33 * effective_block_cells
        + 2 * q_count * np.dtype(np.float64).itemsize
    )

    return QuantileLossResult(
        quantiles=q,
        predictions=p,
        targets=t,
        residuals=residuals,
        direction_states=direction_states,
        loss_terms=loss_terms,
        gradients=gradients,
        update_ids=update_ids,
        loss=float(loss),
        total_loss=float(total_loss),
        loss_by_quantile=loss_by_quantile,
        loss_by_sample=loss_by_sample,
        gradient_sum_by_quantile=gradient_sum_by_quantile,
        gradient_mean_by_quantile=gradient_mean_by_quantile,
        direction_counts=direction_counts,
        boundary_count=counts[DIRECTION_BOUNDARY],
        cell_count=cell_count,
        start_update_id=start_update_id,
        boundary_policy=policy,
        block_cells=effective_block_cells,
        estimated_scratch_bytes=int(estimated_scratch_bytes),
        input_bytes=input_bytes,
        sample_ids=resolved_ids,
    )


def quantile_loss_per_sample(
    predictions: Any,
    targets: Any,
    quantiles: Sequence[float] | np.ndarray,
    *,
    sample_ids: Sequence[str] | None = None,
    boundary_policy: str = "zero",
    start_update_id: int = 0,
) -> QuantileLossResult:
    """Straight per-cell Python reference and throughput baseline."""
    policy = _validate_policy(boundary_policy)
    start_update_id = int(start_update_id)
    p, t, q = normalize_quantile_inputs(predictions, targets, quantiles)
    n, q_count = p.shape
    input_bytes = int(p.nbytes + t.nbytes + q.nbytes)
    resolved_ids = (
        [str(value) for value in sample_ids]
        if sample_ids is not None
        else [str(i) for i in range(n)]
    )
    if len(resolved_ids) != n:
        raise QuantileValidationError("sample_ids length does not match samples")
    if n == 0:
        return _empty_result(
            q,
            p,
            t,
            start_update_id=start_update_id,
            boundary_policy=policy,
            block_cells=1,
            input_bytes=input_bytes,
            sample_ids=resolved_ids,
        )

    residuals = np.empty((n, q_count), dtype=np.float64)
    loss_terms = np.empty((n, q_count), dtype=np.float64)
    gradients = np.empty((n, q_count), dtype=np.float64)
    direction_states = np.empty((n, q_count), dtype=np.int8)
    update_ids = np.empty((n, q_count), dtype=np.int64)
    loss_parts: list[float] = []
    loss_sum_by_quantile = [0.0] * q_count
    gradient_sum_by_quantile = [0.0] * q_count
    counts = {label: 0 for label in DIRECTION_STATE_LABELS.values()}

    for i in range(n):
        for j in range(q_count):
            target_value = float(t[i]) if t.ndim == 1 else float(t[i, j])
            prediction_value = float(p[i, j])
            quantile_value = float(q[j])
            residual = target_value - prediction_value
            code, term, gradient = _scalar_cell(
                residual, quantile_value, policy
            )
            residuals[i, j] = residual
            loss_terms[i, j] = term
            gradients[i, j] = gradient
            direction_states[i, j] = code
            update_ids[i, j] = start_update_id + i * q_count + j
            loss_parts.append(term)
            loss_sum_by_quantile[j] += term
            gradient_sum_by_quantile[j] += gradient
            counts[DIRECTION_STATE_LABELS[code]] += 1

    cell_count = n * q_count
    total_loss = math.fsum(loss_parts)
    return QuantileLossResult(
        quantiles=q,
        predictions=p,
        targets=t,
        residuals=residuals,
        direction_states=direction_states,
        loss_terms=loss_terms,
        gradients=gradients,
        update_ids=update_ids,
        loss=total_loss / cell_count,
        total_loss=total_loss,
        loss_by_quantile=np.asarray(loss_sum_by_quantile, dtype=np.float64) / n,
        loss_by_sample=np.mean(loss_terms, axis=1, dtype=np.float64),
        gradient_sum_by_quantile=np.asarray(
            gradient_sum_by_quantile, dtype=np.float64
        ),
        gradient_mean_by_quantile=np.asarray(
            gradient_sum_by_quantile, dtype=np.float64
        )
        / n,
        direction_counts=counts,
        boundary_count=counts[DIRECTION_STATE_LABELS[DIRECTION_BOUNDARY]],
        cell_count=cell_count,
        start_update_id=start_update_id,
        boundary_policy=policy,
        block_cells=1,
        estimated_scratch_bytes=0,
        input_bytes=input_bytes,
        sample_ids=resolved_ids,
    )


def central_high_precision_reference(
    predictions: Any,
    targets: Any,
    quantiles: Sequence[float] | np.ndarray,
    *,
    boundary_policy: str = "zero",
    precision: int = 80,
) -> QuantileLossResult:
    """Decimal scalar oracle used by adversarial acceptance checks."""
    policy = _validate_policy(boundary_policy)
    getcontext().prec = precision
    p, t, q = normalize_quantile_inputs(predictions, targets, quantiles)
    n, q_count = p.shape
    input_bytes = int(p.nbytes + t.nbytes + q.nbytes)
    resolved_ids = [str(i) for i in range(n)]

    residuals = np.empty((n, q_count), dtype=np.float64)
    loss_terms = np.empty((n, q_count), dtype=np.float64)
    gradients = np.empty((n, q_count), dtype=np.float64)
    direction_states = np.empty((n, q_count), dtype=np.int8)
    update_ids = np.empty((n, q_count), dtype=np.int64)
    loss_sum_by_quantile = [Decimal(0) for _ in range(q_count)]
    gradient_sum_by_quantile = [Decimal(0) for _ in range(q_count)]
    counts = {label: 0 for label in DIRECTION_STATE_LABELS.values()}
    total_loss = Decimal(0)

    for i in range(n):
        for j in range(q_count):
            target_float = float(t[i]) if t.ndim == 1 else float(t[i, j])
            prediction_float = float(p[i, j])
            quantile_float = float(q[j])
            residual_decimal = (
                Decimal(target_float) - Decimal(prediction_float)
            )
            quantile_decimal = Decimal(quantile_float)

            if residual_decimal > 0:
                code = DIRECTION_BELOW_TARGET
                loss_decimal = quantile_decimal * residual_decimal
                gradient_decimal = -quantile_decimal
            elif residual_decimal < 0:
                code = DIRECTION_ABOVE_TARGET
                loss_decimal = (
                    Decimal(1) - quantile_decimal
                ) * (-residual_decimal)
                gradient_decimal = Decimal(1) - quantile_decimal
            elif policy == "left":
                code = DIRECTION_BOUNDARY
                loss_decimal = Decimal(0)
                gradient_decimal = -quantile_decimal
            elif policy == "right":
                code = DIRECTION_BOUNDARY
                loss_decimal = Decimal(0)
                gradient_decimal = Decimal(1) - quantile_decimal
            else:
                code = DIRECTION_BOUNDARY
                loss_decimal = Decimal(0)
                gradient_decimal = Decimal(0)

            residuals[i, j] = float(residual_decimal)
            loss_terms[i, j] = float(loss_decimal)
            gradients[i, j] = float(gradient_decimal)
            direction_states[i, j] = code
            update_ids[i, j] = i * q_count + j
            total_loss += loss_decimal
            loss_sum_by_quantile[j] += loss_decimal
            gradient_sum_by_quantile[j] += gradient_decimal
            counts[DIRECTION_STATE_LABELS[code]] += 1

    cell_count = n * q_count
    return QuantileLossResult(
        quantiles=q,
        predictions=p,
        targets=t,
        residuals=residuals,
        direction_states=direction_states,
        loss_terms=loss_terms,
        gradients=gradients,
        update_ids=update_ids,
        loss=float(total_loss / Decimal(cell_count)),
        total_loss=float(total_loss),
        loss_by_quantile=np.asarray(
            [float(value / Decimal(n)) for value in loss_sum_by_quantile],
            dtype=np.float64,
        ),
        loss_by_sample=np.mean(loss_terms, axis=1, dtype=np.float64),
        gradient_sum_by_quantile=np.asarray(
            [float(value) for value in gradient_sum_by_quantile],
            dtype=np.float64,
        ),
        gradient_mean_by_quantile=np.asarray(
            [float(value / Decimal(n)) for value in gradient_sum_by_quantile],
            dtype=np.float64,
        ),
        direction_counts=counts,
        boundary_count=counts[DIRECTION_STATE_LABELS[DIRECTION_BOUNDARY]],
        cell_count=cell_count,
        start_update_id=0,
        boundary_policy=policy,
        block_cells=1,
        estimated_scratch_bytes=0,
        input_bytes=input_bytes,
        sample_ids=resolved_ids,
    )
