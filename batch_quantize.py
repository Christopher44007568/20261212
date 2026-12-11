"""Batch decimal quantization with exact round-half-even semantics.

For each input value ``x`` and a decimal place count ``ndigits`` this module
computes the exact decimal product ``P = x * 10**ndigits`` (the exact decimal
expansion of the binary float ``x``) and rounds it to an integer with
round-half-even (banker's rounding), matching IEEE 754 / ``decimal`` semantics.

Outputs per batch (see :class:`QuantizeResult`):

* ``integers``        -- quantized int64 values (0 at error positions)
* ``directions``      -- rounding direction: +1 rounded up, -1 rounded down,
  0 exact (0 at error positions)
* ``remainders``      -- float64 of the exact remainder ``P - q`` (NaN at error
  positions; zero remainders are normalized to ``+0.0``, negative zero inputs
  therefore never leak a ``-0.0`` remainder)
* ``remainder_state`` -- exact sum (``math.fsum``) of the batch's non-error
  remainders.  It is computed from the current batch only: nothing is carried
  over from previous batches, and an empty batch always yields ``0.0``.
* ``coverage``        -- ``(min, max)`` of the non-error quantized integers,
  or ``None`` when there are none (e.g. an empty batch)
* ``errors``          -- sorted indices that could not be quantized: non-finite
  inputs or products whose rounded value does not fit in int64

Two execution paths are provided:

* :func:`quantize_batch` -- vectorized fast path.  For ``0 <= ndigits <= 22``
  (where ``10**ndigits`` is exactly representable in float64) it uses
  error-free transformations (Dekker TwoProd / Knuth TwoSum) so the product,
  the remainder and its sign are exact.  Any element the fast path cannot
  prove exact (half-way ties, huge/tiny magnitudes, non-finite inputs) is
  recomputed element-wise with exact ``decimal`` arithmetic, so the result is
  bit-identical to the per-value reference for every element.
* :func:`quantize_reference` -- the straightforward per-value exact path used
  as the ground-truth reference and as the throughput baseline.

``ndigits`` outside ``[0, 22]`` is fully supported; such batches transparently
use the exact per-value path.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "QuantizeResult",
    "quantize_batch",
    "quantize_reference",
    "BatchQuantizer",
]

_BLOCK = 4096               # elements per vectorized block (bounds temporaries)
_SPLITTER = 134217729.0     # 2**27 + 1, Dekker splitter for float64
_FAST_NDIGITS_MAX = 22      # 10**k is exact in float64 for 0 <= k <= 22
_SAFE_MIN = 2.0 ** -900     # |scaled| below this -> exact fallback
_SAFE_MAX_IN = 2.0 ** 990   # |value| above this -> exact fallback
_TIE_TOL = 1e-14            # conservative half-way distance tolerance
_INT64_MIN = -(2 ** 63)
_INT64_MAX = 2 ** 63 - 1
_EXACT_PREC = 1500          # decimal precision; exact for every float64 input


@dataclass
class QuantizeResult:
    """Result of quantizing one batch (see module docstring for semantics)."""

    integers: np.ndarray        # int64, shape (n,)
    directions: np.ndarray      # int8 in {-1, 0, +1}, shape (n,)
    remainders: np.ndarray      # float64, shape (n,)
    remainder_state: float      # exact fsum of non-error remainders
    coverage: Optional[Tuple[int, int]]  # (min, max) of non-error integers
    errors: List[int]           # sorted indices that failed to quantize


def _exact_one(value, ndigits: int):
    """Quantize a single value with exact decimal arithmetic.

    Returns ``(integer, direction, remainder, is_error)``.  This is the
    ground-truth per-value computation shared by the reference path and by
    the fast path's element-wise fallback.
    """
    fx = float(value)
    if not math.isfinite(fx):
        return 0, 0, math.nan, True
    with localcontext() as ctx:
        ctx.prec = _EXACT_PREC
        product = Decimal(fx) * (Decimal(10) ** ndigits)
        q = product.to_integral_value(rounding=ROUND_HALF_EVEN)
        if q < _INT64_MIN or q > _INT64_MAX:
            return 0, 0, math.nan, True
        r = product - q
    remainder = float(r) + 0.0  # normalize -0.0 to +0.0
    if r > 0:
        direction = -1  # value sat above the integer: rounded down
    elif r < 0:
        direction = 1   # value sat below the integer: rounded up
    else:
        direction = 0
    return int(q), direction, remainder, False


def _finalize(
    integers: np.ndarray,
    directions: np.ndarray,
    remainders: np.ndarray,
    errors: List[int],
) -> QuantizeResult:
    """Compute remainder state and coverage from the non-error positions."""
    if errors:
        keep = np.ones(integers.size, dtype=bool)
        keep[errors] = False
        state = math.fsum(memoryview(remainders[keep]))
        covered = integers[keep]
    else:
        state = math.fsum(memoryview(remainders))
        covered = integers
    coverage = (int(covered.min()), int(covered.max())) if covered.size else None
    return QuantizeResult(
        integers=integers,
        directions=directions,
        remainders=remainders,
        remainder_state=float(state),
        coverage=coverage,
        errors=errors,
    )


def _fast_path_blocks(
    arr: np.ndarray,
    ndigits: int,
    integers: np.ndarray,
    directions: np.ndarray,
    remainders: np.ndarray,
) -> List[int]:
    """Vectorized exact quantization; returns indices needing exact fallback.

    The exact product ``P = arr * 10**ndigits`` is computed as ``p + perr``
    with an error-free TwoProd, so ``r = P - q`` is known exactly as
    ``r_hi + r_lo`` and its float64 rounding and sign are exact.  Elements are
    flagged for the exact per-value fallback whenever this cannot be proven
    (ties within tolerance, huge/tiny magnitudes, non-finite intermediates).
    """
    scale = 10.0 ** ndigits  # exact for 0 <= ndigits <= 22
    sh = _SPLITTER * scale
    sh = sh - (sh - scale)
    sl = scale - sh

    fallback: List[int] = []
    n = arr.size
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for start in range(0, n, _BLOCK):
            a = arr[start:start + _BLOCK]

            # Dekker TwoProd: a * scale == p + perr exactly.
            p = a * scale
            t = a * _SPLITTER
            ah = t - (t - a)
            al = a - ah
            perr = ((ah * sh - p) + (ah * sl + al * sh)) + al * sl

            qf = np.rint(p)          # round-half-even, correctly rounded
            base = p - qf            # exact (Sterbenz / trivial cases)

            # Knuth TwoSum: r_hi + r_lo == base + perr == P - qf exactly.
            r_hi = base + perr
            bp = r_hi - base
            ap = r_hi - bp
            r_lo = (base - ap) + (perr - bp)

            mag = np.abs(p)
            bad = (
                ~np.isfinite(p)
                | (mag >= 2.0 ** 51)
                | ((mag != 0.0) & (mag < _SAFE_MIN))
                | (np.abs(a) >= _SAFE_MAX_IN)
                | (np.abs(r_hi) >= 0.5 - _TIE_TOL)
            )

            # direction = -sign(remainder), remainder = r_hi + r_lo exactly.
            d = np.zeros(a.size, dtype=np.int8)
            d[(r_hi > 0.0) | ((r_hi == 0.0) & (r_lo > 0.0))] = -1
            d[(r_hi < 0.0) | ((r_hi == 0.0) & (r_lo < 0.0))] = 1

            end = start + a.size
            integers[start:end] = np.clip(qf, -2.0 ** 62, 2.0 ** 62).astype(np.int64)
            directions[start:end] = d
            remainders[start:end] = r_hi + 0.0  # normalize -0.0 to +0.0

            if bad.any():
                fallback.extend((np.nonzero(bad)[0] + start).tolist())
    return fallback


def quantize_batch(values: Sequence[float], ndigits: int) -> QuantizeResult:
    """Quantize a batch of values; bit-identical to :func:`quantize_reference`.

    Uses the vectorized fast path for ``0 <= ndigits <= 22`` and the exact
    per-value path otherwise.  No state is shared between calls.
    """
    ndigits = operator.index(ndigits)
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)

    integers = np.zeros(n, dtype=np.int64)
    directions = np.zeros(n, dtype=np.int8)
    remainders = np.zeros(n, dtype=np.float64)
    errors: List[int] = []

    if n:
        if 0 <= ndigits <= _FAST_NDIGITS_MAX:
            fallback = _fast_path_blocks(arr, ndigits, integers, directions, remainders)
        else:
            fallback = list(range(n))
        for i in fallback:
            q, d, r, is_error = _exact_one(arr[i], ndigits)
            if is_error:
                errors.append(i)
            integers[i] = q
            directions[i] = d
            remainders[i] = r

    return _finalize(integers, directions, remainders, errors)


def quantize_reference(values: Sequence[float], ndigits: int) -> QuantizeResult:
    """Per-value exact reference path (ground truth and throughput baseline)."""
    ndigits = operator.index(ndigits)
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)

    integers = np.zeros(n, dtype=np.int64)
    directions = np.zeros(n, dtype=np.int8)
    remainders = np.zeros(n, dtype=np.float64)
    errors: List[int] = []

    for i in range(n):
        q, d, r, is_error = _exact_one(arr[i], ndigits)
        if is_error:
            errors.append(i)
        integers[i] = q
        directions[i] = d
        remainders[i] = r

    return _finalize(integers, directions, remainders, errors)


class BatchQuantizer:
    """Quantizes consecutive batches with a fixed decimal place count.

    The quantizer stores configuration only.  Every call is independent:
    remainder state never leaks from one batch into the next, and an empty
    batch always reports ``remainder_state == 0.0`` and ``coverage is None``.
    """

    def __init__(self, ndigits: int):
        self.ndigits = operator.index(ndigits)

    def quantize(self, values: Sequence[float]) -> QuantizeResult:
        return quantize_batch(values, self.ndigits)

    __call__ = quantize
