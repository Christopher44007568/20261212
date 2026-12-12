"""Stateful batch stream with monotonic update IDs and checkpoint recovery."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .core import (
    QuantileLossResult,
    _validate_policy,
    normalize_quantile_inputs,
    quantile_loss_batch,
)
from .errors import CheckpointError, DuplicateUpdateError, QuantileValidationError

CHECKPOINT_SCHEMA = "quantile-regression-checkpoint-v1"
CHECKPOINT_FILENAME = "quantile-regression-checkpoint.json"


@dataclasses.dataclass(frozen=True)
class QuantileBatch:
    """One named batch of samples and the quantile columns applied to it."""

    batch_id: str
    predictions: Any
    targets: Any
    quantiles: Sequence[float]
    sample_ids: Sequence[str] | None = None


@dataclasses.dataclass
class BatchCommit:
    """Durable accounting record for one committed batch."""

    batch_id: str
    start_update_id: int
    cell_count: int
    sample_count: int
    quantile_count: int
    quantiles: list[float]
    sample_ids: list[str]
    loss_sum: float
    payload_fingerprint: str


@dataclasses.dataclass
class StreamOutcome:
    """Result of processing one batch through a stream."""

    result: QuantileLossResult
    batch_id: str
    status: str
    replayed: bool
    new_cell_count: int
    duplicate_cell_count: int
    next_update_id: int
    committed_cell_count: int
    loss_sum: float
    checkpoint_path: str | None


class QuantileLossStream:
    """Exactly-once sample-quantile update ledger.

    Every committed cell receives one monotonic update ID.  A new batch may not
    reuse a ``(sample_id, quantile)`` identity.  Replaying a committed
    ``batch_id`` recomputes the same numerical result and original update IDs
    without advancing the ledger or accumulating its loss again.
    """

    def __init__(
        self,
        *,
        boundary_policy: str = "zero",
        checkpoint_dir: str | Path | None = None,
        resume_count: int = 0,
    ) -> None:
        self.boundary_policy = _validate_policy(boundary_policy)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.next_update_id = 0
        self.committed_cell_count = 0
        self.loss_sum = 0.0
        self.resume_count = int(resume_count)
        self.processed_keys: dict[tuple[str, float], int] = {}
        self.completed_batches: dict[str, BatchCommit] = {}

    @property
    def checkpoint_path(self) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        return self.checkpoint_dir / CHECKPOINT_FILENAME

    @staticmethod
    def _key(sample_id: str, quantile: float) -> tuple[str, float]:
        return str(sample_id), float(quantile)

    @staticmethod
    def _payload_fingerprint(
        predictions: np.ndarray,
        targets: np.ndarray,
        quantiles: np.ndarray,
        sample_ids: Sequence[str],
    ) -> str:
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(predictions).tobytes())
        digest.update(np.ascontiguousarray(targets).tobytes())
        digest.update(np.ascontiguousarray(quantiles).tobytes())
        digest.update("\x00".join(sample_ids).encode("utf-8"))
        return digest.hexdigest()

    def state_summary(self) -> dict[str, Any]:
        return {
            "next_update_id": self.next_update_id,
            "committed_cell_count": self.committed_cell_count,
            "loss_sum": self.loss_sum,
            "processed_key_count": len(self.processed_keys),
            "completed_batch_count": len(self.completed_batches),
            "resume_count": self.resume_count,
        }

    def process_batch(self, batch: QuantileBatch) -> StreamOutcome:
        """Process, account for and optionally checkpoint one batch."""
        if not isinstance(batch.batch_id, str) or not batch.batch_id:
            raise QuantileValidationError("batch_id must be a non-empty string")

        predictions, targets, quantiles = normalize_quantile_inputs(
            batch.predictions, batch.targets, batch.quantiles
        )
        n, q_count = predictions.shape
        if batch.sample_ids is None:
            sample_ids = [f"{batch.batch_id}:{i}" for i in range(n)]
        else:
            sample_ids = [str(value) for value in batch.sample_ids]
            if len(sample_ids) != n:
                raise QuantileValidationError(
                    f"sample_ids length {len(sample_ids)} != batch sample count {n}"
                )
        quantile_values = [float(value) for value in quantiles]
        payload_fingerprint = self._payload_fingerprint(
            predictions, targets, quantiles, sample_ids
        )

        existing_commit = self.completed_batches.get(batch.batch_id)
        if existing_commit is not None:
            if existing_commit.quantiles != quantile_values:
                raise CheckpointError(
                    f"batch {batch.batch_id!r} was replayed with different quantiles"
                )
            if existing_commit.sample_ids != sample_ids:
                raise CheckpointError(
                    f"batch {batch.batch_id!r} was replayed with different sample IDs"
                )
            if existing_commit.payload_fingerprint != payload_fingerprint:
                raise CheckpointError(
                    f"batch {batch.batch_id!r} was replayed with different payload"
                )
            result = quantile_loss_batch(
                predictions,
                targets,
                quantiles,
                sample_ids=sample_ids,
                boundary_policy=self.boundary_policy,
                start_update_id=existing_commit.start_update_id,
            )
            return StreamOutcome(
                result=result,
                batch_id=batch.batch_id,
                status="replayed",
                replayed=True,
                new_cell_count=0,
                duplicate_cell_count=result.cell_count,
                next_update_id=self.next_update_id,
                committed_cell_count=self.committed_cell_count,
                loss_sum=self.loss_sum,
                checkpoint_path=(
                    str(self.checkpoint_path) if self.checkpoint_path else None
                ),
            )

        keys: list[tuple[str, float]] = []
        seen_in_batch: set[tuple[str, float]] = set()
        for sample_id in sample_ids:
            for quantile in quantile_values:
                key = self._key(sample_id, quantile)
                if key in seen_in_batch:
                    raise DuplicateUpdateError(
                        f"duplicate sample-quantile identity in batch {batch.batch_id!r}: {key}"
                    )
                if key in self.processed_keys:
                    raise DuplicateUpdateError(
                        f"sample-quantile {key} was already committed by another batch"
                    )
                seen_in_batch.add(key)
                keys.append(key)

        result = quantile_loss_batch(
            predictions,
            targets,
            quantiles,
            sample_ids=sample_ids,
            boundary_policy=self.boundary_policy,
            start_update_id=self.next_update_id,
        )

        update_ids = result.update_ids.reshape(-1).tolist()
        for key, update_id in zip(keys, update_ids, strict=True):
            self.processed_keys[key] = int(update_id)

        commit = BatchCommit(
            batch_id=batch.batch_id,
            start_update_id=self.next_update_id,
            cell_count=result.cell_count,
            sample_count=n,
            quantile_count=q_count,
            quantiles=quantile_values,
            sample_ids=sample_ids,
            loss_sum=result.total_loss,
            payload_fingerprint=payload_fingerprint,
        )
        self.completed_batches[batch.batch_id] = commit
        self.next_update_id += result.cell_count
        self.committed_cell_count += result.cell_count
        self.loss_sum += result.total_loss

        checkpoint_path: str | None = None
        if self.checkpoint_dir is not None:
            checkpoint_path = self.save_checkpoint()

        return StreamOutcome(
            result=result,
            batch_id=batch.batch_id,
            status="committed",
            replayed=False,
            new_cell_count=result.cell_count,
            duplicate_cell_count=0,
            next_update_id=self.next_update_id,
            committed_cell_count=self.committed_cell_count,
            loss_sum=self.loss_sum,
            checkpoint_path=checkpoint_path,
        )

    def checkpoint_data(self) -> dict[str, Any]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "boundary_policy": self.boundary_policy,
            "next_update_id": self.next_update_id,
            "committed_cell_count": self.committed_cell_count,
            "loss_sum": self.loss_sum,
            "resume_count": self.resume_count,
            "processed_keys": [
                [sample_id, quantile, update_id]
                for (sample_id, quantile), update_id in self.processed_keys.items()
            ],
            "completed_batches": [
                dataclasses.asdict(commit)
                for commit in self.completed_batches.values()
            ],
        }

    def save_checkpoint(self, path: str | Path | None = None) -> str:
        """Atomically write the ledger and cumulative accounting state."""
        destination = Path(path) if path is not None else self.checkpoint_path
        if destination is None:
            raise CheckpointError("this stream has no checkpoint path")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(self.checkpoint_data(), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return str(destination)


def load_checkpoint(path: str | Path) -> QuantileLossStream:
    """Load a stream previously written by :meth:`QuantileLossStream.save_checkpoint`."""
    checkpoint_path = Path(path)
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint does not exist: {checkpoint_path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {checkpoint_path}: {exc}") from exc

    if data.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointError(
            f"unsupported checkpoint schema: {data.get('schema')!r}"
        )

    stream = QuantileLossStream(
        boundary_policy=data.get("boundary_policy", "zero"),
        checkpoint_dir=checkpoint_path.parent,
        resume_count=int(data.get("resume_count", 0)) + 1,
    )
    stream.next_update_id = int(data["next_update_id"])
    stream.committed_cell_count = int(data["committed_cell_count"])
    stream.loss_sum = float(data["loss_sum"])

    for entry in data.get("processed_keys", []):
        try:
            sample_id, quantile, update_id = entry
        except (TypeError, ValueError) as exc:
            raise CheckpointError("malformed processed_keys entry") from exc
        stream.processed_keys[(str(sample_id), float(quantile))] = int(update_id)

    for raw_commit in data.get("completed_batches", []):
        try:
            commit = BatchCommit(**raw_commit)
        except TypeError as exc:
            raise CheckpointError("malformed batch commit") from exc
        stream.completed_batches[commit.batch_id] = commit

    return stream
