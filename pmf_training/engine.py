"""Versioned streaming probabilistic matrix factorization trainer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .errors import (
    CheckpointFormatError,
    DuplicateRatingError,
    InvalidRatingError,
    VersionConflictError,
)
from .identity import canonical_entity_id, deterministic_factors
from .python_kernel import PythonKernel
from .types import (
    EntitySnapshot,
    ObjectiveReport,
    PMFConfig,
    PMFSnapshot,
    RatingRecord,
    ShardRunReport,
    UpdateResult,
)

CHECKPOINT_FORMAT = "pmf-checkpoint/1"


@dataclass(slots=True)
class StoredPair:
    user_id: str
    item_id: str
    rating: float
    sequence: int
    record_id: str | None = None
    version: int | None = None
    timestamp: float | int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "item_id": self.item_id,
            "rating": self.rating,
            "sequence": self.sequence,
            "record_id": self.record_id,
            "version": self.version,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StoredPair":
        return cls(
            user_id=str(data["user_id"]),
            item_id=str(data["item_id"]),
            rating=float(data["rating"]),
            sequence=int(data["sequence"]),
            record_id=data.get("record_id"),
            version=data.get("version"),
            timestamp=data.get("timestamp"),
        )


class PMFTrainer:
    """One canonical factor state per active user and item.

    The trainer never allocates an entity for an unknown prediction.  Accepted
    ``(user, item)`` pairs form the deduplication ledger; checkpoint loading
    restores both factors and that ledger atomically.
    """

    def __init__(self, config: PMFConfig | None = None) -> None:
        self.config = config or PMFConfig()
        self.config.validate()
        self._lock = threading.RLock()
        self._kernel = self._create_kernel()
        self.backend = getattr(self._kernel, "backend", "unknown")

        self._user_ids: list[str] = []
        self._item_ids: list[str] = []
        self._user_index: dict[str, int] = {}
        self._item_index: dict[str, int] = {}
        self._seen_pairs: dict[tuple[str, str], StoredPair] = {}
        self._seen_record_ids: dict[str, tuple[str, str]] = {}
        self._records: list[tuple[int, int, float]] = []
        self._stored_pairs: list[StoredPair] = []

        self._global_mean = (
            float(self.config.global_mean)
            if self.config.global_mean is not None
            else 0.0
        )
        self._sequence = 0
        self._total_received = 0
        self._total_applied = 0
        self._total_duplicates = 0
        self._total_invalid = 0
        self._total_conflicts = 0
        self._empty_shards = 0
        self._checkpoint_version = 0

    def _create_kernel(self) -> Any:
        if not self.config.use_native:
            return PythonKernel(self.config.rank)
        try:
            from ._native import NativeKernel

            return NativeKernel(self.config.rank)
        except Exception:
            return PythonKernel(self.config.rank)

    @property
    def version(self) -> int:
        return self._sequence

    @property
    def model_version(self) -> int:
        return self._sequence

    @property
    def global_mean(self) -> float:
        return self._global_mean

    @property
    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "received": self._total_received,
                "applied": self._total_applied,
                "duplicates": self._total_duplicates,
                "invalid": self._total_invalid,
                "conflicts": self._total_conflicts,
                "users": len(self._user_ids),
                "items": len(self._item_ids),
                "unique_pairs": len(self._seen_pairs),
                "empty_shards": self._empty_shards,
                "checkpoint_version": self._checkpoint_version,
                "sequence": self._sequence,
            }

    def close(self) -> None:
        kernel = getattr(self, "_kernel", None)
        if kernel is not None and hasattr(kernel, "close"):
            kernel.close()

    @staticmethod
    def coerce_record(record: RatingRecord | dict[str, Any] | tuple[Any, Any, float] | list[Any]) -> RatingRecord:
        if isinstance(record, RatingRecord):
            return record
        if isinstance(record, dict):
            user_id = record.get("user_id", record.get("user", record.get("uid", "")))
            item_id = record.get("item_id", record.get("item", record.get("iid", "")))
            rating = record.get("rating", record.get("score", record.get("value")))
            if rating is None:
                raise InvalidRatingError("rating is missing")
            return RatingRecord(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating),
                record_id=record.get("record_id") or record.get("event_id"),
                version=record.get("version"),
                timestamp=record.get("timestamp") or record.get("ts"),
                shard_id=record.get("shard_id"),
            )
        if isinstance(record, (tuple, list)) and len(record) >= 3:
            user_id, item_id, rating = record[:3]
            record_id = record[3] if len(record) > 3 else None
            return RatingRecord(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating),
                record_id=str(record_id) if record_id is not None else None,
            )
        raise InvalidRatingError(f"unsupported rating record: {type(record).__name__}")

    def _validate_rating(self, rating: float) -> None:
        if not isinstance(rating, (int, float)) or not math.isfinite(float(rating)):
            raise InvalidRatingError("rating must be finite")
        if self.config.rating_min is not None and rating < self.config.rating_min:
            raise InvalidRatingError("rating below configured minimum")
        if self.config.rating_max is not None and rating > self.config.rating_max:
            raise InvalidRatingError("rating above configured maximum")

    def _create_user(self, user_id: str) -> int:
        index = self._user_index.get(user_id)
        if index is not None:
            return index
        factors = deterministic_factors(
            user_id,
            side="user",
            rank=self.config.rank,
            seed=self.config.seed,
            init_scale=self.config.init_scale,
        )
        index = self._kernel.add_user(factors, 0.0, 0, 0)
        self._user_index[user_id] = index
        self._user_ids.append(user_id)
        return index

    def _create_item(self, item_id: str) -> int:
        index = self._item_index.get(item_id)
        if index is not None:
            return index
        factors = deterministic_factors(
            item_id,
            side="item",
            rank=self.config.rank,
            seed=self.config.seed,
            init_scale=self.config.init_scale,
        )
        index = self._kernel.add_item(factors, 0.0, 0, 0)
        self._item_index[item_id] = index
        self._item_ids.append(item_id)
        return index

    def predict(self, user_id: object, item_id: object) -> float:
        """Predict a score without creating state for absent entities."""

        with self._lock:
            user_key = canonical_entity_id(user_id)
            item_key = canonical_entity_id(item_id)
            user_index = self._user_index.get(user_key)
            item_index = self._item_index.get(item_key)
            if user_index is not None and item_index is not None:
                return float(self._kernel.predict(user_index, item_index, self._global_mean))
            if user_index is not None:
                _, bias, _, _ = self._kernel.get_user(user_index)
                return float(self._global_mean + bias)
            if item_index is not None:
                _, bias, _, _ = self._kernel.get_item(item_index)
                return float(self._global_mean + bias)
            return float(self._global_mean)

    def _skipped_result(
        self,
        *,
        user_id: str,
        item_id: str,
        rating: float,
        reason: str,
        invalid: bool,
        duplicate: bool,
    ) -> UpdateResult:
        user_index = self._user_index.get(user_id)
        item_index = self._item_index.get(item_id)
        user_version = self._kernel.get_user(user_index)[2] if user_index is not None else 0
        item_version = self._kernel.get_item(item_index)[2] if item_index is not None else 0
        score = self.predict(user_id, item_id) if user_id and item_id else self._global_mean
        return UpdateResult(
            accepted=False,
            sequence=self._sequence,
            model_version=self._sequence,
            user_id=user_id,
            item_id=item_id,
            rating=rating,
            score_before=score,
            score_after=score,
            residual=None,
            user_version=user_version,
            item_version=item_version,
            user_created=False,
            item_created=False,
            duplicate=duplicate,
            invalid=invalid,
            reason=reason,
        )

    def apply_rating(
        self,
        record: RatingRecord | dict[str, Any] | tuple[Any, Any, float] | list[Any],
        *,
        include_factors: bool = False,
    ) -> UpdateResult:
        """Apply one rating with pair deduplication and monotonic versions."""

        with self._lock:
            self._total_received += 1
            try:
                parsed = self.coerce_record(record)
                user_id = canonical_entity_id(parsed.user_id)
                item_id = canonical_entity_id(parsed.item_id)
                rating = float(parsed.rating)
                if not user_id or not item_id:
                    raise InvalidRatingError("user_id and item_id must be non-empty")
                self._validate_rating(rating)
            except (InvalidRatingError, ValueError, TypeError) as exc:
                self._total_invalid += 1
                user_id = canonical_entity_id(getattr(record, "user_id", "")) if not isinstance(record, dict) else canonical_entity_id(record.get("user_id", record.get("user", "")))
                item_id = canonical_entity_id(getattr(record, "item_id", "")) if not isinstance(record, dict) else canonical_entity_id(record.get("item_id", record.get("item", "")))
                rating_value = 0.0
                try:
                    rating_value = float(getattr(parsed, "rating", 0.0)) if "parsed" in locals() else 0.0
                except Exception:
                    rating_value = 0.0
                return self._skipped_result(
                    user_id=user_id,
                    item_id=item_id,
                    rating=rating_value,
                    reason=str(exc),
                    invalid=True,
                    duplicate=False,
                )

            pair_key = (user_id, item_id)
            existing = self._seen_pairs.get(pair_key)
            record_id_key = parsed.record_id or None
            if record_id_key is not None and record_id_key in self._seen_record_ids:
                self._total_duplicates += 1
                return self._skipped_result(
                    user_id=user_id,
                    item_id=item_id,
                    rating=rating,
                    reason="duplicate record_id",
                    invalid=False,
                    duplicate=True,
                )
            if existing is not None:
                self._total_duplicates += 1
                reason = "duplicate user-item pair"
                if existing.rating != rating:
                    self._total_conflicts += 1
                    reason = "conflicting duplicate user-item pair kept with first rating"
                    if self.config.conflict_policy == "error":
                        raise DuplicateRatingError(
                            f"conflicting ratings for {user_id}/{item_id}: "
                            f"{existing.rating!r} != {rating!r}"
                        )
                return self._skipped_result(
                    user_id=user_id,
                    item_id=item_id,
                    rating=rating,
                    reason=reason,
                    invalid=False,
                    duplicate=True,
                )

            if self.config.global_mean is None:
                self._global_mean += (rating - self._global_mean) / (self._sequence + 1.0)
            global_mean = self._global_mean

            user_created = user_id not in self._user_index
            item_created = item_id not in self._item_index
            user_index = self._create_user(user_id)
            item_index = self._create_item(item_id)

            info, user_after, item_after = self._kernel.update(
                user_index,
                item_index,
                rating,
                global_mean,
                self.config.learning_rate,
                self.config.factor_regularization,
                self.config.bias_regularization,
                return_factors=include_factors,
            )
            self._sequence += 1
            sequence = self._sequence
            self._total_applied += 1
            stored = StoredPair(
                user_id=user_id,
                item_id=item_id,
                rating=rating,
                sequence=sequence,
                record_id=record_id_key,
                version=parsed.version,
                timestamp=parsed.timestamp,
            )
            self._seen_pairs[pair_key] = stored
            self._stored_pairs.append(stored)
            self._records.append((user_index, item_index, rating))
            if record_id_key is not None:
                self._seen_record_ids[record_id_key] = pair_key

            regularization = None
            if self.config.emit_regularization:
                _, _, regularization = self._kernel.regularization(
                    self.config.factor_regularization,
                    self.config.bias_regularization,
                )

            return UpdateResult(
                accepted=True,
                sequence=sequence,
                model_version=sequence,
                user_id=user_id,
                item_id=item_id,
                rating=rating,
                score_before=float(info.score_before),
                score_after=float(info.score_after),
                residual=float(info.residual),
                user_version=int(info.user_version),
                item_version=int(info.item_version),
                user_created=user_created,
                item_created=item_created,
                user_factor=user_after or [],
                item_factor=item_after or [],
                regularization=float(regularization) if regularization is not None else None,
            )

    def update_rating(
        self,
        user_id: object,
        item_id: object,
        rating: float,
        *,
        record_id: str | None = None,
        include_factors: bool = False,
    ) -> UpdateResult:
        result = self.apply_rating(
            RatingRecord(
                user_id=str(user_id),
                item_id=str(item_id),
                rating=float(rating),
                record_id=record_id,
            ),
            include_factors=include_factors,
        )
        if result.invalid:
            raise InvalidRatingError(result.reason or "invalid rating")
        return result

    def current_objective(self) -> ObjectiveReport:
        with self._lock:
            data_loss, factor_regularization, bias_regularization, total = (
                self._kernel.objective(
                    self._records,
                    self._global_mean,
                    self.config.factor_regularization,
                    self.config.bias_regularization,
                )
            )
            return ObjectiveReport(
                rating_count=len(self._records),
                unique_pair_count=len(self._seen_pairs),
                data_loss=float(data_loss),
                factor_regularization=float(factor_regularization),
                bias_regularization=float(bias_regularization),
                regularization=float(factor_regularization + bias_regularization),
                total_objective=float(total),
            )

    def _entity_snapshots(self) -> tuple[tuple[EntitySnapshot, ...], tuple[EntitySnapshot, ...]]:
        users: list[EntitySnapshot] = []
        for entity_id in self._user_ids:
            index = self._user_index[entity_id]
            factors, bias, version, update_count = self._kernel.get_user(index)
            users.append(
                EntitySnapshot(
                    entity_id=entity_id,
                    factor=tuple(float(value) for value in factors),
                    bias=float(bias),
                    version=int(version),
                    update_count=int(update_count),
                )
            )
        items: list[EntitySnapshot] = []
        for entity_id in self._item_ids:
            index = self._item_index[entity_id]
            factors, bias, version, update_count = self._kernel.get_item(index)
            items.append(
                EntitySnapshot(
                    entity_id=entity_id,
                    factor=tuple(float(value) for value in factors),
                    bias=float(bias),
                    version=int(version),
                    update_count=int(update_count),
                )
            )
        return tuple(users), tuple(items)

    def _compute_digest(
        self,
        *,
        global_mean: float,
        sequence: int,
        users: tuple[EntitySnapshot, ...],
        items: tuple[EntitySnapshot, ...],
        objective: ObjectiveReport,
        pairs: list[StoredPair],
    ) -> str:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "config": self.config.to_dict(),
            "global_mean": global_mean,
            "sequence": sequence,
            "users": [entity.to_dict() for entity in users],
            "items": [entity.to_dict() for entity in items],
            "pairs": [pair.to_dict() for pair in pairs],
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def snapshot(self, *, include_factors: bool = True) -> PMFSnapshot:
        with self._lock:
            objective = self.current_objective()
            users, items = self._entity_snapshots()
            digest = self._compute_digest(
                global_mean=self._global_mean,
                sequence=self._sequence,
                users=users,
                items=items,
                objective=objective,
                pairs=self._stored_pairs,
            )
            return PMFSnapshot(
                model_version=self._sequence,
                sequence=self._sequence,
                global_mean=self._global_mean,
                config=self.config,
                users=users,
                items=items,
                objective=objective,
                counts=self.counts,
                digest=digest,
            )

    def verify_integrity(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        issues: list[str] = []
        if len(self._user_ids) != len(set(self._user_ids)):
            issues.append("duplicate user identity")
        if len(self._item_ids) != len(set(self._item_ids)):
            issues.append("duplicate item identity")
        if len(self._seen_pairs) != len(self._stored_pairs):
            issues.append("pair ledger length mismatch")
        if len(self._records) != len(self._stored_pairs):
            issues.append("record store length mismatch")
        for entity in snapshot.users:
            if entity.version != entity.update_count:
                issues.append(f"user version/update mismatch: {entity.entity_id}")
        for entity in snapshot.items:
            if entity.version != entity.update_count:
                issues.append(f"item version/update mismatch: {entity.entity_id}")
        return {
            "ok": not issues,
            "digest": snapshot.digest,
            "issues": issues,
            "user_count": len(snapshot.users),
            "item_count": len(snapshot.items),
            "unique_pairs": snapshot.objective.unique_pair_count,
            "model_version": snapshot.model_version,
        }

    def save_checkpoint(self, path: str | Path) -> str:
        """Atomically write factors, versions, objective ledger, and digest."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.snapshot()
        data = snapshot.to_dict(include_factors=True)
        data["pairs"] = [pair.to_dict() for pair in self._stored_pairs]
        data["checkpoint_version"] = self._checkpoint_version + 1
        payload = json.dumps(
            data,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        temporary_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(temporary_descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
            try:
                directory_fd = os.open(destination.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        self._checkpoint_version += 1
        return str(destination)

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, verify_digest: bool = True) -> "PMFTrainer":
        """Restore one canonical state per entity and its deduplication ledger."""

        checkpoint_path = Path(path)
        try:
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointFormatError(f"cannot read checkpoint {checkpoint_path}: {exc}") from exc
        if data.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointFormatError(
                f"unsupported checkpoint format: {data.get('format')!r}"
            )
        trainer: PMFTrainer | None = None
        try:
            config = PMFConfig.from_dict(data.get("config", {}))
            trainer = cls(config)
            trainer._global_mean = float(data.get("global_mean", 0.0))

            user_rows = data.get("users", [])
            item_rows = data.get("items", [])
            user_ids = [str(row["id"]) for row in user_rows]
            item_ids = [str(row["id"]) for row in item_rows]
            if any(not entity_id for entity_id in user_ids + item_ids):
                raise CheckpointFormatError("checkpoint contains an empty entity id")
            if len(user_ids) != len(set(user_ids)):
                raise CheckpointFormatError("checkpoint contains duplicate user factors")
            if len(item_ids) != len(set(item_ids)):
                raise CheckpointFormatError("checkpoint contains duplicate item factors")

            for row in user_rows:
                entity_id = str(row["id"])
                factors = [float(value) for value in row["factor"]]
                if len(factors) != config.rank:
                    raise CheckpointFormatError(f"rank mismatch for user {entity_id}")
                index = trainer._kernel.add_user(
                    factors,
                    float(row.get("bias", 0.0)),
                    int(row.get("version", 0)),
                    int(row.get("update_count", row.get("version", 0))),
                )
                trainer._user_index[entity_id] = index
                trainer._user_ids.append(entity_id)

            for row in item_rows:
                entity_id = str(row["id"])
                factors = [float(value) for value in row["factor"]]
                if len(factors) != config.rank:
                    raise CheckpointFormatError(f"rank mismatch for item {entity_id}")
                index = trainer._kernel.add_item(
                    factors,
                    float(row.get("bias", 0.0)),
                    int(row.get("version", 0)),
                    int(row.get("update_count", row.get("version", 0))),
                )
                trainer._item_index[entity_id] = index
                trainer._item_ids.append(entity_id)

            pair_rows = data.get("pairs", [])
            pair_keys: set[tuple[str, str]] = set()
            for row in pair_rows:
                stored = StoredPair.from_dict(row)
                key = (stored.user_id, stored.item_id)
                if key in pair_keys or key in trainer._seen_pairs:
                    raise CheckpointFormatError(f"checkpoint contains duplicate pair {key}")
                user_index = trainer._user_index.get(stored.user_id)
                item_index = trainer._item_index.get(stored.item_id)
                if user_index is None or item_index is None:
                    raise CheckpointFormatError(f"pair references missing entity {key}")
                pair_keys.add(key)
                trainer._seen_pairs[key] = stored
                trainer._stored_pairs.append(stored)
                trainer._records.append((user_index, item_index, stored.rating))
                if stored.record_id is not None:
                    trainer._seen_record_ids[stored.record_id] = key

            model_version = int(data.get("model_version", len(pair_rows)))
            if model_version != len(pair_rows):
                raise CheckpointFormatError(
                    f"model version {model_version} does not match {len(pair_rows)} pairs"
                )
            trainer._sequence = model_version
            counts = data.get("counts", {}) if isinstance(data.get("counts"), dict) else {}
            trainer._total_received = int(counts.get("received", model_version))
            trainer._total_applied = int(counts.get("applied", model_version))
            trainer._total_duplicates = int(counts.get("duplicates", 0))
            trainer._total_invalid = int(counts.get("invalid", 0))
            trainer._total_conflicts = int(counts.get("conflicts", 0))
            trainer._empty_shards = int(counts.get("empty_shards", 0))
            trainer._checkpoint_version = int(data.get("checkpoint_version", 1))

            if verify_digest:
                current_digest = trainer.snapshot().digest
                stored_digest = data.get("digest")
                if stored_digest is None or current_digest != stored_digest:
                    raise CheckpointFormatError("checkpoint digest/version verification failed")
            return trainer
        except CheckpointFormatError:
            if trainer is not None:
                trainer.close()
            raise
        except Exception as exc:
            if trainer is not None:
                trainer.close()
            raise CheckpointFormatError(f"invalid PMF checkpoint: {exc}") from exc

    def publish_snapshot(self, expected_version: int | None = None) -> PMFSnapshot:
        snapshot = self.snapshot()
        if expected_version is not None and snapshot.model_version < expected_version:
            raise VersionConflictError(
                f"refusing snapshot version {snapshot.model_version} "
                f"below expected {expected_version}"
            )
        return snapshot

    def apply_records(
        self,
        records: Iterable[RatingRecord | dict[str, Any] | tuple[Any, ...]],
        *,
        shard_id: str = "shard",
        path: str | None = None,
        include_factors: bool = False,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> ShardRunReport:
        """Replay one shard and optionally stream every output event."""

        started = time.perf_counter()
        version_before = self._sequence
        received = accepted = duplicates = invalid = conflicts = 0
        for raw_record in records:
            result = self.apply_rating(raw_record, include_factors=include_factors)
            received += 1
            accepted += int(result.accepted)
            duplicates += int(result.duplicate)
            invalid += int(result.invalid)
            conflicts += int(result.reason is not None and "conflicting" in result.reason)
            if event_sink is not None:
                event_sink(result.to_event(include_factors=include_factors))
        elapsed = max(time.perf_counter() - started, 1e-12)
        objective = self.current_objective()
        empty = received == 0
        if empty:
            self._empty_shards += 1
        checkpoint = None
        if checkpoint_path is not None:
            checkpoint = self.save_checkpoint(checkpoint_path)
        return ShardRunReport(
            shard_id=shard_id,
            path=path,
            received=received,
            accepted=accepted,
            duplicates=duplicates,
            invalid=invalid,
            conflicts=conflicts,
            empty=empty,
            version_before=version_before,
            version_after=self._sequence,
            elapsed_seconds=elapsed,
            throughput_per_second=received / elapsed,
            objective=objective,
            checkpoint_path=checkpoint,
        )

    def run_extra_epochs(
        self,
        epochs: int,
        *,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Run deterministic extra passes over the deduplicated pair store.

        Ingestion deduplicates replay records; optimization epochs intentionally
        revisit the canonical training pairs.  Pair identity and checkpoint
        ledger remain unchanged.
        """

        if epochs < 0:
            raise ValueError("epochs must be non-negative")
        order = sorted(
            range(len(self._stored_pairs)),
            key=lambda index: (
                self._stored_pairs[index].user_id,
                self._stored_pairs[index].item_id,
                self._stored_pairs[index].sequence,
            ),
        )
        for _ in range(epochs):
            for pair_index in order:
                user_index, item_index, rating = self._records[pair_index]
                info, _, _ = self._kernel.update(
                    user_index,
                    item_index,
                    rating,
                    self._global_mean,
                    self.config.learning_rate,
                    self.config.factor_regularization,
                    self.config.bias_regularization,
                    return_factors=False,
                )
                self._sequence += 1
                if event_sink is not None:
                    stored = self._stored_pairs[pair_index]
                    event_sink(
                        {
                            "type": "epoch_update",
                            "sequence": self._sequence,
                            "user_id": stored.user_id,
                            "item_id": stored.item_id,
                            "rating": rating,
                            "score_before": float(info.score_before),
                            "score_after": float(info.score_after),
                            "residual": float(info.residual),
                            "user_version": int(info.user_version),
                            "item_version": int(info.item_version),
                            "regularization": self._kernel.regularization(
                                self.config.factor_regularization,
                                self.config.bias_regularization,
                            )[2]
                            if self.config.emit_regularization
                            else None,
                        }
                    )
        return self._sequence

    def fit(
        self,
        records: Iterable[RatingRecord | dict[str, Any] | tuple[Any, ...]],
        *,
        epochs: int = 1,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> PMFSnapshot:
        """Ingest/deduplicate one streaming pass, then run extra deterministic epochs."""

        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        self.apply_records(records, shard_id="fit", event_sink=event_sink)
        if epochs > 1:
            self.run_extra_epochs(epochs - 1, event_sink=event_sink)
        return self.snapshot()
