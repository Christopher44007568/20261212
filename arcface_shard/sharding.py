"""Class-shard identity, canonical recovery, and coverage verification."""

from __future__ import annotations

import array
import hashlib
import math
import struct
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .errors import (
    DuplicateClassError,
    IncompleteCoverageError,
    MissingTargetClassError,
    NonFiniteInputError,
    ShapeError,
    ZeroNormError,
)
from .model import CoverageReport


def _mark(mask: bytearray, index: int) -> None:
    mask[index >> 3] |= 1 << (index & 7)


def _marked(mask: bytearray, index: int) -> bool:
    return bool(mask[index >> 3] & (1 << (index & 7)))


def _double_array(values: Any) -> array.array:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, array.array):
        if values.typecode != "d":
            return array.array("d", values)
        return array.array("d", values)
    if isinstance(values, (bytes, bytearray, memoryview)):
        view = memoryview(values)
        if view.format not in ("d", "B"):
            view = view.cast("B")
        if view.format == "d":
            result = array.array("d")
            result.frombytes(view.tobytes())
            return result
        if len(view) % 8:
            raise ShapeError("raw weight bytes must be a multiple of 8")
        result = array.array("d")
        result.frombytes(view.tobytes())
        return result
    if not values:
        return array.array("d")
    first = values[0]
    if isinstance(first, (list, tuple, array.array, memoryview)):
        flat = array.array("d")
        for row in values:
            flat.extend(float(value) for value in row)
        return flat
    return array.array("d", (float(value) for value in values))


@dataclass(frozen=True, slots=True)
class ClassShard:
    """One physical shard of classifier rows.

    ``class_ids[k]`` identifies the global class represented by row ``k`` of
    ``weights``.  Empty shards are valid and contribute nothing to the
    denominator.
    """

    class_ids: tuple[int, ...]
    weights: array.array
    shard_id: str = ""
    checksum: str = ""

    def __post_init__(self) -> None:
        ids = tuple(int(value) for value in self.class_ids)
        rows = _double_array(self.weights)
        object.__setattr__(self, "class_ids", ids)
        object.__setattr__(self, "weights", rows)
        if len(set(ids)) != len(ids):
            raise DuplicateClassError("a class id is repeated within one shard")
        if any(value < 0 for value in ids):
            raise ShapeError("class ids must be non-negative")
        if ids and not self.shard_id:
            object.__setattr__(
                self, "shard_id", f"classes-{min(ids)}-{max(ids)}"
            )
        if self.checksum:
            actual = self.digest()
            if actual != self.checksum:
                raise ShapeError(
                    f"shard {self.shard_id!r} checksum mismatch: "
                    f"metadata says {self.checksum}, payload is {actual}"
                )

    @classmethod
    def contiguous(
        cls,
        start: int,
        count: int,
        weights: Any,
        *,
        shard_id: str = "",
    ) -> "ClassShard":
        ids = tuple(range(int(start), int(start) + int(count)))
        return cls(ids, _double_array(weights), shard_id=shard_id)

    @property
    def class_count(self) -> int:
        return len(self.class_ids)

    @property
    def ids(self) -> tuple[int, ...]:
        return self.class_ids

    @property
    def matrix(self) -> array.array:
        return self.weights

    @property
    def weight(self) -> array.array:
        return self.weights

    def rows(self, dim: int) -> list[array.array]:
        if dim <= 0:
            raise ShapeError("dim must be positive")
        if len(self.weights) != len(self.class_ids) * dim:
            raise ShapeError(
                f"shard {self.shard_id!r} has {len(self.weights)} weights, "
                f"expected {len(self.class_ids) * dim}"
            )
        return [
            self.weights[index * dim : (index + 1) * dim]
            for index in range(len(self.class_ids))
        ]

    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(b"arcface-class-shard-v1\0")
        digest.update(struct.pack("<qq", len(self.class_ids), len(self.weights)))
        for class_id in self.class_ids:
            digest.update(struct.pack("<q", class_id))
        digest.update(self.weights.tobytes())
        return digest.hexdigest()

    def to_dict(self, *, include_weights: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "shard_id": self.shard_id,
            "class_ids": list(self.class_ids),
            "class_count": self.class_count,
            "checksum": self.checksum or self.digest(),
        }
        if include_weights:
            result["weights"] = list(self.weights)
        return result


def coerce_shard(value: Any) -> ClassShard:
    if isinstance(value, ClassShard):
        return value
    if isinstance(value, Mapping):
        if "class_ids" in value:
            class_ids = value["class_ids"]
        elif "start" in value and "count" in value:
            start = int(value["start"])
            count = int(value["count"])
            class_ids = range(start, start + count)
        else:
            raise ShapeError("class shard mapping needs class_ids or start/count")
        weights = value.get("weights", ())
        return ClassShard(
            tuple(class_ids),
            _double_array(weights),
            shard_id=str(value.get("shard_id", "")),
            checksum=str(value.get("checksum", "")),
        )
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return ClassShard(tuple(value[0]), _double_array(value[1]))
    raise ShapeError(f"cannot interpret class shard object {type(value).__name__}")


def _canonical_block(shard: ClassShard, dim: int) -> ClassShard:
    if not shard.class_ids:
        if shard.weights:
            raise ShapeError(
                f"empty shard {shard.shard_id!r} must not contain weights"
            )
        return shard
    rows = shard.rows(dim)
    order = sorted(range(len(shard.class_ids)), key=shard.class_ids.__getitem__)
    ids = tuple(shard.class_ids[index] for index in order)
    if order == list(range(len(order))):
        weights = shard.weights
    else:
        weights = array.array("d")
        for index in order:
            weights.extend(rows[index])
    return ClassShard(ids, weights, shard_id=shard.shard_id)


def _row_norms(weights: array.array, rows: int, dim: int) -> list[float]:
    try:
        from .native import row_norms

        norms = row_norms(weights, rows, dim)
        return list(norms)
    except Exception:
        pass
    norms: list[float] = []
    for row in range(rows):
        total = 0.0
        start = row * dim
        for value in weights[start : start + dim]:
            if not math.isfinite(value):
                raise NonFiniteInputError("class weights contain NaN or infinity")
            total += value * value
        norm = math.sqrt(total)
        if not norm > 0.0 or not math.isfinite(norm):
            raise ZeroNormError(f"class row {row} has zero or invalid L2 norm")
        norms.append(norm)
    return norms


@dataclass(frozen=True, slots=True)
class ClassBank:
    """Canonical, immutable global vocabulary recovered from shards."""

    expected_classes: int
    dim: int
    shards: tuple[ClassShard, ...]
    coverage: CoverageReport
    weight_norms: array.array
    row_offsets: tuple[int, ...]
    locations: tuple[tuple[int, int] | None, ...]
    canonical_row_ids: tuple[int, ...]
    canonical_norms: array.array
    strict: bool = True

    @property
    def class_count(self) -> int:
        return self.expected_classes

    @property
    def num_classes(self) -> int:
        return self.expected_classes

    @property
    def weights(self) -> array.array:
        return self.densify_weights()

    @property
    def total_rows(self) -> int:
        return sum(len(shard.class_ids) for shard in self.shards)

    @property
    def class_order(self) -> tuple[int, ...]:
        return self.coverage.class_order

    def verify(self) -> CoverageReport:
        """Re-run the cheap completeness proof before every hot-path call.

        This scans every declared class row, so the measured throughput covers
        the same class-completeness work that protects a missing tail shard
        from silently changing the softmax denominator.
        """

        count = self.expected_classes
        seen = bytearray((count + 7) // 8)
        duplicate: list[int] = []
        total = 0
        for shard in self.shards:
            total += len(shard.class_ids)
            for class_id in shard.class_ids:
                if class_id < 0 or class_id >= count:
                    raise ShapeError(
                        f"class id {class_id} outside declared vocabulary "
                        f"0..{count - 1}"
                    )
                if _marked(seen, class_id):
                    duplicate.append(class_id)
                _mark(seen, class_id)
        observed = total - len(duplicate)
        missing = tuple(
            index for index in range(count) if not _marked(seen, index)
        )
        complete = not duplicate and not missing
        if incomplete_should_raise(self, complete, missing, duplicate):
            raise IncompleteCoverageError(missing)
        return CoverageReport(
            expected_classes=count,
            observed_classes=observed,
            complete=complete,
            shard_count=len(self.shards),
            nonempty_shard_count=sum(bool(shard.class_ids) for shard in self.shards),
            shard_class_counts=tuple(len(shard.class_ids) for shard in self.shards),
            sample_counts=(0,) * count,
            missing_class_ids=missing,
            duplicate_class_ids=tuple(duplicate),
            checksum=self.coverage.checksum,
            verification_items=total + count,
            verification_bytes=len(seen),
            class_order=self.coverage.class_order,
        )

    def with_sample_counts(self, counts: Sequence[int]) -> CoverageReport:
        base = self.verify()
        return CoverageReport(
            expected_classes=base.expected_classes,
            observed_classes=base.observed_classes,
            complete=base.complete,
            shard_count=base.shard_count,
            nonempty_shard_count=base.nonempty_shard_count,
            shard_class_counts=base.shard_class_counts,
            sample_counts=tuple(int(value) for value in counts),
            missing_class_ids=base.missing_class_ids,
            duplicate_class_ids=base.duplicate_class_ids,
            checksum=base.checksum,
            verification_items=base.verification_items,
            verification_bytes=base.verification_bytes,
            class_order=base.class_order,
        )

    def location(self, class_id: int) -> tuple[int, int]:
        try:
            found = self.locations[class_id]
        except IndexError as exc:
            raise MissingTargetClassError(
                f"target class {class_id} is not in the sharded vocabulary"
            ) from exc
        if found is None:
            raise MissingTargetClassError(
                f"target class {class_id} is absent from all supplied shards"
            )
        return found

    def target_row(self, class_id: int) -> int:
        shard_index, row = self.location(class_id)
        return self.row_offsets[shard_index] + row

    def densify_weights(self) -> array.array:
        result = array.array("d", [0.0]) * (self.expected_classes * self.dim)
        for class_id in range(self.expected_classes):
            location = self.locations[class_id]
            if location is None:
                continue
            shard_index, row = location
            source = self.shards[shard_index].weights
            begin = row * self.dim
            output = class_id * self.dim
            result[output : output + self.dim] = source[begin : begin + self.dim]
        return result

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "format": "arcface-class-bank-v1",
            "expected_classes": self.expected_classes,
            "dim": self.dim,
            "class_order": list(self.coverage.class_order),
            "checksum": self.coverage.checksum,
            "shards": [shard.to_dict() for shard in self.shards],
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> "ClassBank":
        if snapshot.get("format") != "arcface-class-bank-v1":
            raise ShapeError("unsupported class bank snapshot format")
        bank = build_bank(
            snapshot["shards"],
            expected_classes=int(snapshot["expected_classes"]),
            dim=int(snapshot["dim"]),
            strict=strict,
        )
        expected = snapshot.get("checksum")
        if expected and bank.coverage.checksum != expected:
            raise ShapeError("restored class bank checksum mismatch")
        return bank


def incomplete_should_raise(
    bank: ClassBank,
    complete: bool,
    missing: tuple[int, ...],
    duplicate: list[int],
) -> bool:
    if not bank.strict:
        return False
    if duplicate:
        raise DuplicateClassError(f"duplicate global class ids: {duplicate[:16]}")
    return not complete and bool(missing)


def build_bank(
    shards: Iterable[Any],
    *,
    expected_classes: int | None = None,
    dim: int | None = None,
    strict: bool = True,
) -> ClassBank:
    parsed = [coerce_shard(value) for value in shards]
    if not parsed:
        raise ShapeError("at least one class shard is required (it may be empty)")
    widths = {len(value.weights) // len(value.class_ids) for value in parsed if value.class_ids}
    if dim is None:
        if len(widths) != 1:
            raise ShapeError("cannot infer embedding dim from inconsistent shards")
        dim = widths.pop()
    dim = int(dim)
    if dim <= 0:
        raise ShapeError("dim must be positive")
    for shard in parsed:
        if len(shard.weights) != len(shard.class_ids) * dim:
            raise ShapeError(
                f"shard {shard.shard_id!r} has {len(shard.weights)} weights, "
                f"expected {len(shard.class_ids) * dim}"
            )

    all_ids = [class_id for shard in parsed for class_id in shard.class_ids]
    if expected_classes is None:
        expected_classes = max(all_ids, default=-1) + 1
    expected_classes = int(expected_classes)
    if expected_classes <= 0:
        raise ShapeError("expected_classes must be positive")
    if all_ids and max(all_ids) >= expected_classes:
        raise ShapeError(
            f"class id {max(all_ids)} outside declared vocabulary "
            f"0..{expected_classes - 1}"
        )

    blocks = [_canonical_block(shard, dim) for shard in parsed]
    blocks.sort(
        key=lambda shard: (
            shard.class_ids[0] if shard.class_ids else expected_classes + 1,
            shard.shard_id,
        )
    )

    seen = bytearray((expected_classes + 7) // 8)
    duplicate: list[int] = []
    locations: list[tuple[int, int] | None] = [None] * expected_classes
    for shard_index, shard in enumerate(blocks):
        for row, class_id in enumerate(shard.class_ids):
            if _marked(seen, class_id):
                duplicate.append(class_id)
            _mark(seen, class_id)
            locations[class_id] = (shard_index, row)
    missing = tuple(
        index for index in range(expected_classes) if not _marked(seen, index)
    )
    complete = not duplicate and not missing
    if strict and duplicate:
        raise DuplicateClassError(f"duplicate global class ids: {duplicate[:16]}")
    if strict and missing:
        raise IncompleteCoverageError(missing)

    checksum = hashlib.sha256()
    checksum.update(b"arcface-class-bank-v1\0")
    checksum.update(struct.pack("<qqq", expected_classes, dim, len(blocks)))
    norms = array.array("d", [0.0]) * expected_classes
    block_norms = [
        _row_norms(shard.weights, len(shard.class_ids), dim)
        if shard.class_ids
        else []
        for shard in blocks
    ]
    for class_id in range(expected_classes):
        location = locations[class_id]
        if location is None:
            continue
        shard_index, row = location
        shard = blocks[shard_index]
        checksum.update(struct.pack("<q", class_id))
        start = row * dim
        row_bytes = shard.weights[start : start + dim].tobytes()
        checksum.update(row_bytes)
        norms[class_id] = block_norms[shard_index][row]

    class_order = tuple(range(expected_classes)) if complete else tuple(
        index for index in range(expected_classes) if _marked(seen, index)
    )
    offsets = [0]
    for shard in blocks:
        offsets.append(offsets[-1] + len(shard.class_ids))
    canonical_row_ids = tuple(
        class_id for shard in blocks for class_id in shard.class_ids
    )
    canonical_norms = array.array(
        "d", (norms[class_id] for class_id in canonical_row_ids)
    )
    coverage = CoverageReport(
        expected_classes=expected_classes,
        observed_classes=len(all_ids) - len(duplicate),
        complete=complete,
        shard_count=len(blocks),
        nonempty_shard_count=sum(bool(shard.class_ids) for shard in blocks),
        shard_class_counts=tuple(len(shard.class_ids) for shard in blocks),
        sample_counts=(0,) * expected_classes,
        missing_class_ids=missing,
        duplicate_class_ids=tuple(duplicate),
        checksum=checksum.hexdigest(),
        verification_items=len(all_ids) + expected_classes,
        verification_bytes=len(seen),
        class_order=class_order,
    )
    bank = ClassBank(
        expected_classes=expected_classes,
        dim=dim,
        shards=tuple(blocks),
        coverage=coverage,
        weight_norms=norms,
        row_offsets=tuple(offsets),
        locations=tuple(locations),
        canonical_row_ids=canonical_row_ids,
        canonical_norms=canonical_norms,
        strict=strict,
    )
    return bank


def restore_shards(
    shards: Iterable[Any],
    *,
    num_classes: int | None = None,
    dim: int | None = None,
    strict: bool = True,
) -> ClassBank:
    """Recover one canonical vocabulary from arbitrarily ordered shards."""

    return build_bank(
        shards,
        expected_classes=num_classes,
        dim=dim,
        strict=strict,
    )


def verify_coverage(bank: ClassBank) -> CoverageReport:
    return bank.verify()


ClassWeightShard = ClassShard
restore_class_shards = restore_shards
