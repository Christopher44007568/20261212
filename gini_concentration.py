"""Exact Gini concentration over sharded record streams.

The tracker keeps a value -> count histogram plus the identity of the
objects sitting at the upper sort boundary, so its state grows with the
number of distinct values rather than the number of records.  Results are
computed with the exact sorted-order formula and are identical no matter
how the input is split into shards.

Output fields
-------------
coefficient
    Exact Gini coefficient of the observed values, or ``None`` when the
    sample is empty.
n
    Effective sample count (total number of ingested records).
sort_boundary
    ``{"lower": min, "upper": max}`` of the exact sorted order, or
    ``None`` when the sample is empty.
tail_identity
    Ids of the objects tied at the upper sort boundary (the top tail),
    sorted ascending for determinism.
status
    ``"ok"``, ``"empty"``, ``"all_zero"`` or ``"negative_input"``.
    Negative values are never dropped: they are flagged here and still
    included in the exact computation.
"""

from __future__ import annotations

from typing import Dict, Hashable, Iterable, List, Optional, Tuple

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_ALL_ZERO = "all_zero"
STATUS_NEGATIVE = "negative_input"


class GiniConcentration:
    """Incremental exact Gini tracker.

    Records are ``(object_id, value)`` pairs; plain numbers are also
    accepted and get sequential integer ids.
    """

    __slots__ = ("_counts", "_n", "_total", "_min", "_max", "_tail_ids",
                 "_saw_negative", "_auto_id")

    def __init__(self) -> None:
        self._counts: Dict[float, int] = {}
        self._n: int = 0
        self._total: float = 0.0
        self._min: Optional[float] = None
        self._max: Optional[float] = None
        self._tail_ids: List[Hashable] = []
        self._saw_negative: bool = False
        self._auto_id: int = 0

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------
    def add(self, value: float, object_id: Hashable = None) -> None:
        if object_id is None:
            object_id = self._auto_id
            self._auto_id += 1
        v = float(value)
        self._counts[v] = self._counts.get(v, 0) + 1
        self._n += 1
        self._total += v
        if v < 0:
            self._saw_negative = True
        if self._min is None or v < self._min:
            self._min = v
        if self._max is None or v > self._max:
            self._max = v
            self._tail_ids = [object_id]
        elif v == self._max:
            self._tail_ids.append(object_id)

    def add_shard(self, records: Iterable) -> None:
        """Ingest one shard.  Items are values or ``(object_id, value)``."""
        for rec in records:
            if isinstance(rec, tuple):
                self.add(rec[1], rec[0])
            else:
                self.add(rec)

    # ------------------------------------------------------------------
    # exact computation
    # ------------------------------------------------------------------
    def _coefficient(self) -> Optional[float]:
        if self._n == 0:
            return None
        if self._total == 0.0:
            if not self._saw_negative:
                # Every value is exactly zero.
                return 0.0
            # Signed values summing to zero: the coefficient is
            # undefined (zero denominator), reported as None.
            return None
        # Exact sorted-order formula, grouped by distinct value:
        #   G = sum_i w_i * v_i / (n * total)
        #   w_i = c_i * (2 * C_{i-1} + c_i - n)
        # where values v_i are ascending and C_{i-1} is the cumulative
        # count before group i.  This equals the textbook formula
        # sum_j (2j - n - 1) x_(j) / (n * sum x) applied to the fully
        # expanded sorted sample.
        n = self._n
        numerator = 0.0
        cumulative = 0
        for v in sorted(self._counts):
            c = self._counts[v]
            weight = c * (2 * cumulative + c - n)
            numerator += weight * v
            cumulative += c
        return numerator / (n * self._total)

    def result(self) -> dict:
        n = self._n
        if n == 0:
            status = STATUS_EMPTY
        elif self._saw_negative:
            status = STATUS_NEGATIVE
        elif self._total == 0.0:
            status = STATUS_ALL_ZERO
        else:
            status = STATUS_OK

        if n == 0:
            boundary = None
            tail: List[Hashable] = []
        else:
            boundary = {"lower": self._min, "upper": self._max}
            tail = sorted(self._tail_ids, key=_id_sort_key)

        return {
            "coefficient": self._coefficient(),
            "n": n,
            "sort_boundary": boundary,
            "tail_identity": tail,
            "status": status,
        }

    @property
    def distinct_values(self) -> int:
        """Size of the retained state, which grows with distinct values."""
        return len(self._counts)


def _id_sort_key(x: Hashable):
    # Deterministic order across mixed id types: numbers before text.
    return (isinstance(x, str), x)


# ----------------------------------------------------------------------
# exact sorted reference (independent implementation for verification)
# ----------------------------------------------------------------------
def reference_result(records: Iterable) -> dict:
    """Brute-force reference: fully sorts the expanded sample."""
    items: List[Tuple[Hashable, float]] = []
    auto = 0
    for rec in records:
        if isinstance(rec, tuple):
            items.append((rec[0], float(rec[1])))
        else:
            items.append((auto, float(rec)))
            auto += 1

    n = len(items)
    if n == 0:
        return {
            "coefficient": None,
            "n": 0,
            "sort_boundary": None,
            "tail_identity": [],
            "status": STATUS_EMPTY,
        }

    values = sorted(v for _, v in items)
    total = sum(values)
    saw_negative = values[0] < 0

    if saw_negative:
        status = STATUS_NEGATIVE
    elif total == 0.0:
        status = STATUS_ALL_ZERO
    else:
        status = STATUS_OK

    if total == 0.0:
        # All-zero sample -> 0.0; signed values summing to zero ->
        # undefined (zero denominator), reported as None.
        coefficient: Optional[float] = None if saw_negative else 0.0
    else:
        numerator = sum((2 * (j + 1) - n - 1) * x for j, x in enumerate(values))
        coefficient = numerator / (n * total)

    upper = values[-1]
    tail = sorted((oid for oid, v in items if v == upper), key=_id_sort_key)

    return {
        "coefficient": coefficient,
        "n": n,
        "sort_boundary": {"lower": values[0], "upper": upper},
        "tail_identity": tail,
        "status": status,
    }
