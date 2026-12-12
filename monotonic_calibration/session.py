"""Recoverable streaming monotonic-regression session."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from .pava import (
    DEFAULT_SOURCE_ID,
    MonotonicError,
    MonotonicFit,
    PavaEngine,
    check_equal_lengths,
    coerce_floats,
)


CHECKPOINT_FORMAT = "monotonic-calibration-checkpoint"
CHECKPOINT_VERSION = 1


class MonotonicCalibrationSession:
    """Process ordered score shards and resume from a durable checkpoint.

    Empty shards are valid and do not change the PAVA stack or identifier
    sequence. Checkpoint restoration rebuilds the same block arrays, so final
    segment endpoint keys and ordinals match a single full-batch fit.
    """

    def __init__(
        self,
        *,
        job_id: str | None = None,
        merge_equal: bool = True,
        default_source: str | int = DEFAULT_SOURCE_ID,
    ) -> None:
        self.job_id = job_id or f"monotonic-{os.getpid()}"
        self.merge_equal = merge_equal
        self.engine = PavaEngine(
            merge_equal=merge_equal, default_source=default_source
        )
        self.last_feature: float | None = None
        self.batch_sequence = 0
        self.empty_batches = 0
        self.recovery_count = 0
        self.checkpoint_sequence = 0
        self.checkpoint_ids: list[str] = []
        self.status = "active"
        self.interruption: dict[str, Any] | None = None

    def add_batch(
        self,
        features: Sequence[float],
        targets: Sequence[float],
        weights: Sequence[float] | None = None,
        *,
        source_id: str | int = DEFAULT_SOURCE_ID,
        source_ids: Sequence[str | int] | None = None,
        batch_id: str | int | None = None,
    ) -> dict[str, Any]:
        xs = coerce_floats(features, "features")
        ys = coerce_floats(targets, "targets")
        ws = None if weights is None else coerce_floats(weights, "weights")
        if source_ids is not None:
            check_equal_lengths(len(xs), ys, ws, source_ids)
        else:
            check_equal_lengths(len(xs), ys, ws)

        self.batch_sequence += 1
        resolved_batch_id = (
            str(batch_id) if batch_id is not None else f"B-{self.batch_sequence:06d}"
        )
        samples_before = self.engine.processed
        blocks_before = self.engine.block_count_live
        violations_before = len(self.engine.violation_records)
        merges_before = self.engine.merges

        if not xs:
            self.empty_batches += 1
            return {
                "batch_id": resolved_batch_id,
                "n_samples": 0,
                "start_index": samples_before,
                "end_index": samples_before - 1,
                "empty": True,
                "segments_before": blocks_before,
                "segments_after": blocks_before,
                "violations_added": 0,
                "merges_added": 0,
            }

        for index in range(len(xs) - 1):
            if xs[index] > xs[index + 1]:
                raise MonotonicError(
                    f"batch {resolved_batch_id} features must be nondecreasing; "
                    f"decrease at local position {index}"
                )
        if self.last_feature is not None and xs[0] < self.last_feature:
            raise MonotonicError(
                f"batch {resolved_batch_id} starts at {xs[0]!r}, before the "
                f"previous stream feature {self.last_feature!r}; shards must be "
                "ordered by feature"
            )
        self.last_feature = xs[-1]

        self.engine.add_coerced(
            xs,
            ys,
            ws,
            source_id=source_id,
            source_ids=source_ids,
        )

        return {
            "batch_id": resolved_batch_id,
            "n_samples": len(xs),
            "start_index": samples_before,
            "end_index": self.engine.processed - 1,
            "empty": False,
            "segments_before": blocks_before,
            "segments_after": self.engine.block_count_live,
            "violations_added": len(self.engine.violation_records) - violations_before,
            "merges_added": self.engine.merges - merges_before,
        }

    def checkpoint(self, *, reason: str = "periodic") -> dict[str, Any]:
        self.checkpoint_sequence += 1
        checkpoint_id = f"CP-{self.checkpoint_sequence:06d}"
        self.checkpoint_ids = [*self.checkpoint_ids, checkpoint_id]
        engine = self.engine

        blocks: list[dict[str, Any]] = []
        for index in range(engine.block_count_live):
            provenance = None
            if engine.block_provenance[index] is not None:
                provenance = [
                    [source_id, float(entry[0]), int(entry[1])]
                    for source_id, entry in engine.block_provenance[index].items()
                ]
            blocks.append(
                {
                    "start": engine.block_start[index],
                    "end": engine.block_end[index],
                    "count": engine.block_count[index],
                    "x_left": engine.block_x_left[index],
                    "x_right": engine.block_x_right[index],
                    "weight_sum": engine.block_weight_sum[index],
                    "weighted_sum": engine.block_weighted_sum[index],
                    "value": engine.block_value[index],
                    "source": engine.block_source[index],
                    "provenance": provenance,
                }
            )

        return {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "job_id": self.job_id,
            "checkpoint_id": checkpoint_id,
            "checkpoint_sequence": self.checkpoint_sequence,
            "reason": reason,
            "status": self.status,
            "merge_equal": self.merge_equal,
            "processed": engine.processed,
            "last_feature": self.last_feature,
            "batch_sequence": self.batch_sequence,
            "empty_batches": self.empty_batches,
            "recovery_count": self.recovery_count,
            "checkpoint_ids": list(self.checkpoint_ids),
            "interruption": self.interruption,
            "counters": {
                "positive_samples": engine.positive_samples,
                "zero_weight_samples": engine.zero_weight_samples,
                "merges": engine.merges,
                "equal_merges": engine.equal_merges,
                "batches": engine.batches,
            },
            "blocks": blocks,
            "violations": [list(record) for record in engine.violation_records],
        }

    def suspend(self, reason: str = "injected_interruption") -> dict[str, Any]:
        self.status = "interrupted"
        self.interruption = {
            "state": "interrupted",
            "reason": reason,
            "processed": self.engine.processed,
            "last_checkpoint_id": None,
        }
        checkpoint = self.checkpoint(reason=reason)
        self.interruption["last_checkpoint_id"] = checkpoint["checkpoint_id"]
        checkpoint["interruption"] = dict(self.interruption)
        return checkpoint

    def save_checkpoint(self, path: str | Path, *, reason: str = "periodic") -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(self.checkpoint(reason=reason), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        return destination

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any]) -> "MonotonicCalibrationSession":
        if data.get("format") != CHECKPOINT_FORMAT:
            raise MonotonicError("not a monotonic-calibration checkpoint")
        if data.get("version") != CHECKPOINT_VERSION:
            raise MonotonicError(
                f"unsupported checkpoint version: {data.get('version')!r}"
            )

        session = cls(
            job_id=data.get("job_id"),
            merge_equal=bool(data.get("merge_equal", True)),
        )
        session.last_feature = data.get("last_feature")
        session.batch_sequence = int(data.get("batch_sequence", 0))
        session.empty_batches = int(data.get("empty_batches", 0))
        session.recovery_count = int(data.get("recovery_count", 0)) + 1
        session.checkpoint_ids = [str(item) for item in data.get("checkpoint_ids", [])]
        session.checkpoint_sequence = int(
            data.get("checkpoint_sequence", len(session.checkpoint_ids))
        )
        session.interruption = data.get("interruption") or {
            "state": "recovered",
            "reason": "checkpoint_restore",
        }
        session.status = "recovered"

        engine = session.engine
        engine.processed = int(data["processed"])
        counters = data.get("counters", {})
        engine.positive_samples = int(counters.get("positive_samples", 0))
        engine.zero_weight_samples = int(counters.get("zero_weight_samples", 0))
        engine.merges = int(counters.get("merges", 0))
        engine.equal_merges = int(counters.get("equal_merges", 0))
        engine.batches = int(counters.get("batches", 0))
        engine.violation_records = [
            tuple(record) for record in data.get("violations", [])
        ]

        for block_data in data.get("blocks", []):
            provenance = None
            if block_data.get("provenance") is not None:
                provenance = {
                    entry[0]: [float(entry[1]), int(entry[2])]
                    for entry in block_data["provenance"]
                }
            engine.block_start.append(int(block_data["start"]))
            engine.block_end.append(int(block_data["end"]))
            engine.block_count.append(int(block_data["count"]))
            engine.block_x_left.append(float(block_data["x_left"]))
            engine.block_x_right.append(float(block_data["x_right"]))
            engine.block_weight_sum.append(float(block_data["weight_sum"]))
            engine.block_weighted_sum.append(float(block_data["weighted_sum"]))
            engine.block_value.append(float(block_data["value"]))
            engine.block_source.append(block_data.get("source"))
            engine.block_provenance.append(provenance)

        return session

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "MonotonicCalibrationSession":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_checkpoint(data)

    def interruption_report(self) -> dict[str, Any]:
        if self.recovery_count > 0:
            state = "recovered"
        elif self.status == "interrupted":
            state = "interrupted"
        else:
            state = "complete"

        reason = None
        if isinstance(self.interruption, dict):
            reason = self.interruption.get("reason")
        return {
            "state": state,
            "recovery_count": self.recovery_count,
            "checkpoint_ids": list(self.checkpoint_ids),
            "last_reason": reason,
            "status": self.status,
        }

    def finish(
        self,
        queries: Sequence[float] | float | None = None,
        *,
        query_boundary: str = "left",
        out_of_bounds: str = "clip",
    ) -> MonotonicFit:
        fit = self.engine.build_fit(
            queries=queries,
            query_boundary=query_boundary,
            out_of_bounds=out_of_bounds,
            interruption=self.interruption_report(),
            extra_stats={
                "job_id": self.job_id,
                "batch_calls": self.batch_sequence,
                "empty_batches": self.empty_batches,
                "recovery_count": self.recovery_count,
                "checkpoint_count": len(self.checkpoint_ids),
            },
        )
        self.status = "completed"
        return fit


def fit_chunked(
    chunks: Sequence[dict[str, Any]],
    *,
    job_id: str | None = None,
    merge_equal: bool = True,
    queries: Sequence[float] | float | None = None,
) -> MonotonicFit:
    """Convenience helper for an ordered list of batch dictionaries."""
    session = MonotonicCalibrationSession(job_id=job_id, merge_equal=merge_equal)
    for index, chunk in enumerate(chunks):
        session.add_batch(
            chunk["features"],
            chunk["targets"],
            chunk.get("weights"),
            source_id=chunk.get("source_id", f"chunk-{index:04d}"),
            source_ids=chunk.get("weight_sources"),
            batch_id=chunk.get("batch_id", f"chunk-{index:04d}"),
        )
    return session.finish(queries=queries)
