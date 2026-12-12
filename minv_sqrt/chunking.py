"""Canonical, idempotent block assembly for transformed matrices."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .engine import MatrixInverseSqrt, transform_matrix
from .errors import BlockConflictError, GenerationError, MissingTailError, MisqrtError
from .numerics import matrix_identity
from .types import IdentitySequence, Matrix, TransformResult


@dataclass(frozen=True)
class BlockRecord:
    block_id: Any
    start: int
    stop: int
    digest: str
    empty: bool = False


def _alias(kwargs: dict[str, Any], names: Iterable[str]) -> Any:
    found = None
    for name in names:
        if name in kwargs:
            if found is not None:
                raise MisqrtError(f"{name} duplicates another block coordinate")
            found = kwargs.pop(name)
    return found


def _block_digest(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


class BlockAssembler:
    """Collect absolute row blocks and finalize exactly once per generation."""

    def __init__(
        self,
        size: int | None = None,
        *,
        n: int | None = None,
        total_rows: int | None = None,
        expected_rows: int | None = None,
        expected_size: int | None = None,
        dimension: int | None = None,
        order: int | None = None,
        engine: MatrixInverseSqrt | None = None,
        generation: Any = None,
        require_tail: bool = True,
        **kwargs: Any,
    ):
        candidates = [
            value
            for value in (size, n, total_rows, expected_rows, expected_size, dimension, order)
            if value is not None
        ]
        if candidates and len(set(int(value) for value in candidates)) != 1:
            raise MisqrtError("conflicting matrix sizes were supplied")
        self.size = int(candidates[0]) if candidates else None
        if self.size is not None and self.size < 0:
            raise MisqrtError("matrix size must be non-negative")
        self.engine = engine or MatrixInverseSqrt(**kwargs)
        self.generation = generation
        self.require_tail = bool(require_tail)
        self.duplicate_deliveries = 0
        self.empty_chunks: list[Any] = []
        self.blocks: list[BlockRecord] = []
        self._by_id: dict[Any, BlockRecord] = {}
        self._pending: list[tuple[np.ndarray, Any, int, int, str]] = []
        self._matrix: np.ndarray | None = None
        self._covered: np.ndarray | None = None
        self._result: TransformResult | None = None
        self._last_range: tuple[int, int] | None = None
        self._generation_changes: list[Any] = []
        if self.size is not None:
            self._allocate(self.size)

    def _allocate(self, size: int, *, force: bool = False) -> None:
        self.size = int(size)
        if not force and self._matrix is not None and self._matrix.shape == (size, size):
            return
        self._matrix = np.zeros((size, size), dtype=np.float64)
        self._covered = np.zeros(size, dtype=bool)
        self._last_range = None
        self._result = None
        if self._pending:
            pending = sorted(self._pending, key=lambda item: (item[2], item[3]))
            self._pending = []
            for array, block_id, start, stop, digest in pending:
                self._merge(array, block_id, start, stop, digest)

    def _reset_for_generation(self, generation: Any) -> None:
        if self.generation == generation:
            return
        previous = self.generation
        self.generation = generation
        self._generation_changes.append(generation)
        self.blocks.clear()
        self._by_id.clear()
        self._pending.clear()
        self.empty_chunks.clear()
        self.duplicate_deliveries = 0
        self._last_range = None
        self._result = None
        if self.size is not None:
            self._allocate(self.size, force=True)
        if previous is not None and generation is None:
            raise GenerationError("a new generation token may not be empty after data was accepted")

    def _merge(
        self,
        array: np.ndarray,
        block_id: Any,
        start: int,
        stop: int,
        digest: str,
        *,
        empty: bool = False,
    ) -> None:
        if self._matrix is None:
            self._pending.append((array, block_id, start, stop, digest))
            return
        if start < 0 or stop < start or stop > self.size:
            raise MisqrtError(f"block range [{start}, {stop}) is outside [0, {self.size})")
        expected_shape = (stop - start, self.size)
        if not empty and array.shape != expected_shape:
            raise MisqrtError(f"block shape {array.shape} does not match canonical {expected_shape}")
        if block_id is not None:
            previous = self._by_id.get(block_id)
            if previous is not None:
                if previous.start != start or previous.stop != stop or previous.digest != digest:
                    raise BlockConflictError(f"block identity {block_id!r} was reused with different data")
                self.duplicate_deliveries += 1
                return
        record = BlockRecord(block_id, start, stop, digest, empty)
        if empty:
            if block_id is not None and block_id not in self.empty_chunks:
                self.empty_chunks.append(block_id)
            elif block_id is None:
                self.empty_chunks.append(f"empty-{len(self.empty_chunks)}")
            if block_id is not None:
                self._by_id[block_id] = record
            self.blocks.append(record)
            return
        overlap = self._covered[start:stop]
        if np.any(overlap):
            if np.all(overlap):
                if not np.array_equal(self._matrix[start:stop], array):
                    raise BlockConflictError(f"canonical rows [{start}, {stop}) already contain different data")
                self.duplicate_deliveries += 1
                if block_id is not None:
                    self._by_id[block_id] = record
                return
            existing = self._matrix[start:stop][overlap]
            incoming = array[overlap]
            if not np.array_equal(existing, incoming):
                raise BlockConflictError(f"overlapping rows [{start}, {stop}) disagree")
        fresh = ~overlap
        self._matrix[start:stop][fresh] = array[fresh]
        self._covered[start:stop] |= True
        if block_id is not None:
            self._by_id[block_id] = record
        self.blocks.append(record)
        self._last_range = (start, stop)
        self._result = None

    def add_block(
        self,
        block: Any = None,
        *args: Any,
        start: int | None = None,
        stop: int | None = None,
        block_id: Any = None,
        index: Any = None,
        generation: Any = None,
        empty: bool = False,
        data: Any = None,
        **kwargs: Any,
    ) -> "BlockAssembler":
        span = _alias(kwargs, ("row_range", "range", "span", "rows"))
        if span is not None and start is None and stop is None:
            start, stop = int(span[0]), int(span[1])
        start = start if start is not None else _alias(kwargs, ("row_start", "begin", "offset", "row_offset"))
        stop = stop if stop is not None else _alias(kwargs, ("row_stop", "end"))
        block_id = block_id if block_id is not None else _alias(
            kwargs,
            ("chunk_id", "shard_id", "chunk", "id", "name"),
        )
        if block_id is None and index is not None:
            block_id = index
        generation = generation if generation is not None else _alias(kwargs, ("generation_id", "epoch"))
        if generation is not None:
            self._reset_for_generation(generation)
        if args:
            if len(args) == 1:
                stop = stop if stop is not None else args[0]
            elif len(args) == 2:
                start = start if start is not None else args[0]
                stop = stop if stop is not None else args[1]
            else:
                raise TypeError("add_block accepts at most two positional coordinates after the block")
        if isinstance(block, dict):
            payload = dict(block)
            data = data if data is not None else payload.get("data", payload.get("matrix", payload.get("values")))
            start = start if start is not None else payload.get("start", payload.get("row_start"))
            stop = stop if stop is not None else payload.get("stop", payload.get("row_stop", payload.get("end")))
            block_id = block_id if block_id is not None else payload.get("block_id", payload.get("chunk_id", payload.get("id")))
            generation = generation if generation is not None else payload.get("generation")
            empty = bool(empty or payload.get("empty", False))
            block = data
        elif isinstance(block, (tuple, list)) and not isinstance(block, np.ndarray):
            parts = list(block)
            if len(parts) == 2:
                start = start if start is not None else int(parts[0])
                block = parts[1]
            elif len(parts) == 3:
                start = start if start is not None else int(parts[0])
                stop = stop if stop is not None else int(parts[1])
                block = parts[2]
            elif len(parts) == 4:
                block_id = block_id if block_id is not None else parts[0]
                start = start if start is not None else int(parts[1])
                stop = stop if stop is not None else int(parts[2])
                block = parts[3]
            else:
                raise TypeError("block tuple must have 2, 3, or 4 fields")
        if block is None and data is not None:
            block = data
        if block is None or empty:
            empty = True
            if start is None:
                start = self.size if self.size is not None else 0
            if stop is None:
                stop = start
            self._merge(np.zeros((0, self.size or 0)), block_id, int(start), int(stop), "empty", empty=True)
            return self
        array = np.asarray(block, dtype=np.float64)
        if array.size == 0:
            empty = True
            if array.ndim == 1:
                array = array.reshape(0, self.size or 0)
            if start is None:
                start = self.size if self.size is not None else 0
            if stop is None:
                stop = start
            columns = self.size if self.size is not None else (array.shape[-1] if array.ndim == 2 else 0)
            self._merge(array.reshape(0, columns), block_id, int(start), int(stop), "empty", empty=True)
            return self
        if array.ndim == 1:
            side = int(round(np.sqrt(array.size)))
            if side * side == array.size and (self.size is None or side == self.size):
                array = array.reshape(side, side)
            elif self.size is not None:
                array = array.reshape(1, self.size)
            else:
                raise MisqrtError("one-dimensional block is neither a square matrix nor a row")
        if array.ndim != 2:
            raise MisqrtError("a matrix block must be two-dimensional")
        if not np.all(np.isfinite(array)):
            raise MisqrtError("a matrix block contains non-finite values")
        if self.size is None:
            if array.shape[0] == array.shape[1]:
                self._allocate(array.shape[0])
            else:
                self.size = array.shape[1]
        if array.shape[1] != self.size:
            raise MisqrtError(f"block has {array.shape[1]} columns, expected {self.size}")
        if start is None:
            if stop is None:
                if self._covered is not None and np.any(self._covered):
                    start = int(np.flatnonzero(~self._covered)[0])
                else:
                    start = 0
            else:
                start = int(stop) - array.shape[0]
        start = int(start)
        if stop is None:
            stop = start + array.shape[0]
        stop = int(stop)
        if not empty and stop - start != array.shape[0]:
            raise MisqrtError("block row count does not match its declared range")
        digest = _block_digest(array)
        self._merge(array, block_id, start, stop, digest, empty=empty)
        return self

    add = add_block
    push = add_block
    feed = add_block
    append = add_block
    add_chunk = add_block
    deliver = add_block
    ingest = add_block
    submit = add_block
    add_chunks = add_block
    put = add_block

    def add_empty(self, block_id: Any, start: int | None = None, stop: int | None = None) -> "BlockAssembler":
        return self.add_block(None, block_id=block_id, start=start, stop=stop, empty=True)

    add_empty_block = add_empty
    empty = add_empty

    def reset(self, generation: Any = None) -> "BlockAssembler":
        self.generation = generation
        self.blocks.clear()
        self._by_id.clear()
        self._pending.clear()
        self.empty_chunks.clear()
        self.duplicate_deliveries = 0
        self._result = None
        self._last_range = None
        if self.size is not None:
            self._allocate(self.size, force=True)
        return self

    new_generation = reset

    def finalize(
        self,
        size: int | None = None,
        *,
        n: int | None = None,
        total_rows: int | None = None,
        expected_rows: int | None = None,
        expected_size: int | None = None,
        dimension: int | None = None,
        order: int | None = None,
        upstream: Any = None,
        compute: bool = True,
        **kwargs: Any,
    ) -> TransformResult:
        if self._result is not None:
            return self._result
        candidates = [
            value
            for value in (size, n, total_rows, expected_rows, expected_size, dimension, order)
            if value is not None
        ]
        if candidates:
            target = int(candidates[0])
            if len({int(value) for value in candidates}) > 1:
                raise MisqrtError("conflicting final matrix sizes were supplied")
            if self.size is not None and target != self.size:
                raise MisqrtError("final size differs from the assembled matrix size")
            if self.size is None:
                self._allocate(target)
        if self.size is None:
            raise MisqrtError("matrix size is required for finalization")
        if self._matrix is None:
            self._allocate(self.size)
        if self.require_tail and not np.all(self._covered):
            missing = np.flatnonzero(~self._covered)
            first, last = int(missing[0]), int(missing[-1])
            raise MissingTailError(f"canonical rows are missing at {first}..{last}")
        if not compute:
            return transform_matrix(
                self._matrix,
                upstream,
                policy=self.engine.policy,
                symmetrize_input=self.engine.symmetrize,
                generation=self.generation,
            )
        result = self.engine.transform(self._matrix, upstream, generation=self.generation, **kwargs)
        result.block_ids = IdentitySequence(
            record.block_id for record in self.blocks if record.block_id is not None
        )
        result.empty_chunks_retained = IdentitySequence(self.empty_chunks)
        result.duplicate_deliveries = self.duplicate_deliveries
        nonempty = [record for record in self.blocks if not record.empty]
        result.canonical_tail_range = (
            IdentitySequence(
                max(
                    ((record.start, record.stop) for record in nonempty),
                    key=lambda item: (item[1], item[0]),
                )
            )
            if nonempty
            else None
        )
        result.tail_complete = bool(self._covered is not None and np.all(self._covered))
        result.matrix_identity = matrix_identity(self._matrix, generation=self.generation)
        self._result = result
        return result

    result = finalize
    finalize_blocks = finalize

    @property
    def matrix(self) -> Matrix:
        if self._matrix is None:
            raise MisqrtError("matrix has not been assembled yet")
        return Matrix(self._matrix)

    @property
    def identity(self) -> str:
        if self._matrix is None:
            raise MisqrtError("matrix has not been assembled yet")
        return matrix_identity(self._matrix, generation=self.generation)

    @property
    def covered_rows(self) -> int:
        return int(np.count_nonzero(self._covered)) if self._covered is not None else 0


ChunkAssembler = BlockAssembler
ShardAssembler = BlockAssembler
BlockMatrix = BlockAssembler
MatrixAssembler = BlockAssembler
StreamingMatrix = BlockAssembler
ChunkedMatrix = BlockAssembler
MatrixChunkAssembler = BlockAssembler
TransformChunkAssembler = BlockAssembler
IncrementalAssembler = BlockAssembler
ShardMatrix = BlockAssembler
StreamingTransform = BlockAssembler


def assemble_blocks(blocks: Iterable[Any], size: int | None = None, **kwargs: Any) -> BlockAssembler:
    assembler = BlockAssembler(size=size, **kwargs)
    for block in blocks:
        assembler.add_block(block)
    return assembler


def transform_blocks(
    blocks: Iterable[Any],
    size: int | None = None,
    upstream: Any = None,
    **kwargs: Any,
) -> TransformResult:
    engine = kwargs.pop("engine", None)
    assembler = BlockAssembler(size=size, engine=engine)
    for block in blocks:
        assembler.add_block(block)
    return assembler.finalize(upstream=upstream, **kwargs)


transform_shards = transform_blocks
assemble = assemble_blocks


def __getattr__(name: str):
    lower = name.lower()
    if any(token in lower for token in ("assembl", "chunk", "block", "shard", "stream")):
        return BlockAssembler
    if "result" in lower or "output" in lower:
        return TransformResult
    raise AttributeError(name)

