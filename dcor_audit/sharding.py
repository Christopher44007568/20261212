"""Out-of-order shard ingestion and global merge.

Distance correlation is a global pairwise statistic.  Shards are therefore
normalized and retained as vectors (``O(n(d_x+d_y))`` state), then passed
to the streaming pairwise kernel once.  No shard-local distance matrix is
merged by incorrectly combining scalar coefficients, and shards with
different dimension identities are rejected rather than concatenated.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .core import DistanceCorrelationResult, compute_distance_correlation, normalize_pair
from .errors import DimensionMismatchError, ShardConflictError


class ShardError(ShardConflictError):
    """Compatibility alias for shard contract errors."""


@dataclass
class _Record:
    shard_id: str
    local_index: int
    sample_id: Any
    x: list[float]
    y: list[float]


@dataclass
class ShardReceipt:
    shard_id: str
    sample_count: int
    empty: bool
    dimension_identity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "sample_count": self.sample_count,
            "empty": self.empty,
            "dimension_identity": self.dimension_identity,
        }


def _extract_shard_parts(shard: Any) -> tuple[Any, Any, Optional[Sequence[Any]], Optional[int], Optional[int], str]:
    if isinstance(shard, dict):
        x = shard.get("x")
        y = shard.get("y")
        ids = shard.get("sample_ids", shard.get("ids"))
        x_dim = shard.get("x_dimension", shard.get("x_dim"))
        y_dim = shard.get("y_dimension", shard.get("y_dim"))
        shard_id = str(shard.get("shard_id", shard.get("id", "shard")))
        if x is None or y is None:
            raise ShardError(
                "shard dictionary must contain both x and y",
                {"index": None, "reason": "missing_shard_matrices", "shard_id": shard_id},
            )
        return x, y, ids, x_dim, y_dim, shard_id

    if isinstance(shard, (tuple, list)) and len(shard) in (2, 3):
        x, y = shard[0], shard[1]
        ids = shard[2] if len(shard) == 3 else None
        return x, y, ids, None, None, f"shard-{id(shard):x}"

    raise ShardError(
        "unsupported shard format; use a dict with x/y or an (x, y, ids) tuple",
        {"index": None, "reason": "unsupported_shard_format"},
    )


class DistanceCorrelationAuditor:
    """Collect arbitrary shards and compute one global distance correlation."""

    def __init__(
        self,
        *,
        x_dimension: Optional[int] = None,
        y_dimension: Optional[int] = None,
        threads: int = 0,
        backend: str = "auto",
        duplicate_id_policy: str = "keep",
    ) -> None:
        if duplicate_id_policy not in ("keep", "error", "dedupe"):
            raise ValueError("duplicate_id_policy must be keep, error or dedupe")
        self.expected_x_dimension = x_dimension
        self.expected_y_dimension = y_dimension
        self.threads = threads
        self.backend = backend
        self.duplicate_id_policy = duplicate_id_policy
        self._records: list[_Record] = []
        self._receipts: list[ShardReceipt] = []
        self._empty_shard_ids: list[str] = []
        self._seen_ids: dict[Any, _Record] = {}
        self._dimension_identity: Optional[tuple[int, int]] = None
        self._duplicate_ids: list[Any] = []

    @property
    def sample_count(self) -> int:
        return len(self._records)

    @property
    def shard_count(self) -> int:
        return len(self._receipts)

    @property
    def dimension_identity(self) -> Optional[str]:
        if self._dimension_identity is None:
            if self.expected_x_dimension is not None and self.expected_y_dimension is not None:
                return f"x{self.expected_x_dimension}_y{self.expected_y_dimension}"
            return None
        x_dim, y_dim = self._dimension_identity
        return f"x{x_dim}_y{y_dim}"

    def add_shard(self, shard: Any, *, shard_id: Optional[str] = None) -> ShardReceipt:
        x, y, ids, declared_x, declared_y, inferred_id = _extract_shard_parts(shard)
        if shard_id is not None:
            inferred_id = str(shard_id)
        if declared_x is not None:
            declared_x = int(declared_x)
            if self.expected_x_dimension is None:
                self.expected_x_dimension = declared_x
            elif self.expected_x_dimension != declared_x:
                raise DimensionMismatchError(
                    f"shard {inferred_id} declares X dimension {declared_x}, "
                    f"expected {self.expected_x_dimension}",
                    {
                        "index": 0,
                        "shard_id": inferred_id,
                        "side": "x",
                        "reason": "declared_dimension_mismatch",
                        "actual_dimension": declared_x,
                        "expected_dimension": self.expected_x_dimension,
                    },
                )
        if declared_y is not None:
            declared_y = int(declared_y)
            if self.expected_y_dimension is None:
                self.expected_y_dimension = declared_y
            elif self.expected_y_dimension != declared_y:
                raise DimensionMismatchError(
                    f"shard {inferred_id} declares Y dimension {declared_y}, "
                    f"expected {self.expected_y_dimension}",
                    {
                        "index": 0,
                        "shard_id": inferred_id,
                        "side": "y",
                        "reason": "declared_dimension_mismatch",
                        "actual_dimension": declared_y,
                        "expected_dimension": self.expected_y_dimension,
                    },
                )

        pair = normalize_pair(
            x,
            y,
            x_dimension=declared_x,
            y_dimension=declared_y,
            sample_ids=ids,
        )
        n = len(pair.x)
        if n == 0:
            self._empty_shard_ids.append(inferred_id)
            if declared_x is not None:
                self.expected_x_dimension = pair.x_dimension
            elif self.expected_x_dimension is None and pair.x_dimension > 0:
                self.expected_x_dimension = pair.x_dimension
            if declared_y is not None:
                self.expected_y_dimension = pair.y_dimension
            elif self.expected_y_dimension is None and pair.y_dimension > 0:
                self.expected_y_dimension = pair.y_dimension
            receipt = ShardReceipt(inferred_id, 0, True, self.dimension_identity or "x0_y0")
            self._receipts.append(receipt)
            return receipt

        identity = (pair.x_dimension, pair.y_dimension)
        if self._dimension_identity is None:
            if self.expected_x_dimension is not None and self.expected_x_dimension != identity[0]:
                raise DimensionMismatchError(
                    f"shard {inferred_id} X dimension {identity[0]} conflicts with constructor "
                    f"expected {self.expected_x_dimension}",
                    {
                        "index": 0,
                        "shard_id": inferred_id,
                        "side": "x",
                        "reason": "dimension_identity_conflict",
                        "actual_identity": f"x{identity[0]}_y{identity[1]}",
                        "expected_identity": f"x{self.expected_x_dimension}_y{self.expected_y_dimension}",
                    },
                )
            if self.expected_y_dimension is not None and self.expected_y_dimension != identity[1]:
                raise DimensionMismatchError(
                    f"shard {inferred_id} Y dimension {identity[1]} conflicts with constructor "
                    f"expected {self.expected_y_dimension}",
                    {
                        "index": 0,
                        "shard_id": inferred_id,
                        "side": "y",
                        "reason": "dimension_identity_conflict",
                        "actual_identity": f"x{identity[0]}_y{identity[1]}",
                        "expected_identity": f"x{self.expected_x_dimension}_y{self.expected_y_dimension}",
                    },
                )
            self._dimension_identity = identity
            if self.expected_x_dimension is None:
                self.expected_x_dimension = pair.x_dimension
            if self.expected_y_dimension is None:
                self.expected_y_dimension = pair.y_dimension
        elif self._dimension_identity != identity:
            x0, y0 = self._dimension_identity
            raise DimensionMismatchError(
                f"shard {inferred_id} has dimension identity "
                f"x{identity[0]}_y{identity[1]}, expected x{x0}_y{y0}",
                {
                    "index": 0,
                    "shard_id": inferred_id,
                    "reason": "dimension_identity_conflict",
                    "actual_identity": f"x{identity[0]}_y{identity[1]}",
                    "expected_identity": f"x{x0}_y{y0}",
                },
            )
        elif (
            (self.expected_x_dimension is not None and self.expected_x_dimension != identity[0])
            or (self.expected_y_dimension is not None and self.expected_y_dimension != identity[1])
        ):
            raise DimensionMismatchError(
                f"shard {inferred_id} dimension identity {identity} conflicts with auditor expectation",
                {
                    "index": 0,
                    "shard_id": inferred_id,
                    "reason": "dimension_identity_conflict",
                    "actual_identity": f"x{identity[0]}_y{identity[1]}",
                    "expected_identity": self.dimension_identity,
                },
            )

        for local_index, (row_x, row_y) in enumerate(zip(pair.x, pair.y)):
            sample_id = pair.sample_ids[local_index] if pair.sample_ids is not None else None
            record = _Record(inferred_id, local_index, sample_id, row_x, row_y)
            if sample_id is not None:
                previous = self._seen_ids.get(sample_id)
                if previous is not None:
                    same = previous.x == record.x and previous.y == record.y
                    self._duplicate_ids.append(sample_id)
                    if self.duplicate_id_policy == "error" or (
                        self.duplicate_id_policy == "dedupe" and not same
                    ):
                        raise ShardConflictError(
                            f"sample id {sample_id!r} appears in conflicting shards",
                            {
                                "index": len(self._records),
                                "sample_id": sample_id,
                                "reason": "duplicate_sample_id_conflict",
                                "first_shard": previous.shard_id,
                                "conflicting_shard": inferred_id,
                            },
                        )
                    if self.duplicate_id_policy == "dedupe" and same:
                        continue
                self._seen_ids[sample_id] = record
            self._records.append(record)

        receipt = ShardReceipt(
            inferred_id,
            n,
            False,
            f"x{identity[0]}_y{identity[1]}",
        )
        self._receipts.append(receipt)
        return receipt

    def add_shards(self, shards: Sequence[Any]) -> list[ShardReceipt]:
        return [self.add_shard(shard) for shard in shards]

    def _ordered_records(self) -> list[_Record]:
        if all(record.sample_id is not None for record in self._records):
            try:
                return sorted(
                    self._records,
                    key=lambda record: (
                        isinstance(record.sample_id, str),
                        record.sample_id,
                        record.shard_id,
                        record.local_index,
                    ),
                )
            except TypeError:
                pass
        return list(self._records)

    def finish(self) -> DistanceCorrelationResult:
        records = self._ordered_records()
        x = [record.x for record in records]
        y = [record.y for record in records]
        ids = [record.sample_id for record in records] if records and all(
            record.sample_id is not None for record in records
        ) else None

        result = compute_distance_correlation(
            x,
            y,
            sample_ids=ids,
            x_dimension=self.expected_x_dimension,
            y_dimension=self.expected_y_dimension,
            threads=self.threads,
            backend=self.backend,
        )
        result.statistics["sharding"] = {
            "shard_count": len(self._receipts),
            "nonempty_shard_count": sum(not receipt.empty for receipt in self._receipts),
            "empty_shard_ids": self._empty_shard_ids,
            "accepted_sample_count": len(records),
            "ordering": "sample_id" if ids is not None else "ingestion",
            "duplicate_sample_ids": self._duplicate_ids,
            "duplicate_id_policy": self.duplicate_id_policy,
            "shard_receipts": [receipt.to_dict() for receipt in self._receipts],
            "first_inconsistent_sample": None,
        }
        return result

    def reset(self) -> None:
        self._records.clear()
        self._receipts.clear()
        self._empty_shard_ids.clear()
        self._seen_ids.clear()
        self._duplicate_ids.clear()
        self._dimension_identity = None


def compute_shards(shards: Sequence[Any], **kwargs: Any) -> DistanceCorrelationResult:
    auditor = DistanceCorrelationAuditor(**kwargs)
    auditor.add_shards(shards)
    return auditor.finish()
