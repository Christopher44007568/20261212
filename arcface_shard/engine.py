"""Public sharded ArcFace training item."""

from __future__ import annotations

import array
import math
import os
import time
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from .errors import LabelOutOfRangeError, ShapeError
from .model import ArcFaceConfig, ArcFaceResult, CoverageReport, RunStats
from .native import NATIVE_AVAILABLE, compute_native
from .reference import full_vocab_reference
from .sharding import ClassBank, build_bank, restore_shards


def _double_array(values: Sequence[Any]) -> array.array:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, array.array):
        if values.typecode == "d":
            return array.array("d", values)
        return array.array("d", values)
    if not values:
        return array.array("d")
    first = values[0]
    if isinstance(first, (list, tuple, array.array, memoryview)):
        result = array.array("d")
        for row in values:
            result.extend(float(value) for value in row)
        return result
    return array.array("d", (float(value) for value in values))


def _resolve_threads(value: int | None) -> int:
    if value is not None:
        return max(1, int(value))
    configured = os.environ.get("ARCFACE_THREADS")
    if configured:
        try:
            return max(1, int(configured))
        except ValueError:
            pass
    return max(1, min(32, os.cpu_count() or 1))


def _labels(values: Sequence[int]) -> list[int]:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    return [int(value) for value in values]


def _coverage_with_counts(
    coverage: CoverageReport,
    counts: Sequence[int],
) -> CoverageReport:
    return replace(coverage, sample_counts=tuple(int(value) for value in counts))


def _assemble_weight_gradients(
    bank: ClassBank,
    shard_gradients: Sequence[array.array],
) -> array.array:
    result = array.array("d", [0.0]) * (bank.expected_classes * bank.dim)
    dim = bank.dim
    for class_id in range(bank.expected_classes):
        location = bank.locations[class_id]
        if location is None:
            continue
        shard_index, row = location
        source = shard_gradients[shard_index]
        begin = row * dim
        output = class_id * dim
        result[output : output + dim] = source[begin : begin + dim]
    return result


def _split_weight_gradients(
    bank: ClassBank,
    global_gradients: array.array,
) -> tuple[array.array, ...]:
    dim = bank.dim
    result = tuple(
        array.array("d", [0.0]) * (len(shard.class_ids) * dim)
        for shard in bank.shards
    )
    for class_id in range(bank.expected_classes):
        location = bank.locations[class_id]
        if location is None:
            continue
        shard_index, row = location
        source = class_id * dim
        output = row * dim
        result[shard_index][output : output + dim] = global_gradients[
            source : source + dim
        ]
    return result


class ArcFaceTrainer:
    """Stateful training item over one restored global class vocabulary."""

    def __init__(
        self,
        shards: Iterable[Any] | None = None,
        *,
        bank: ClassBank | None = None,
        num_classes: int | None = None,
        dim: int | None = None,
        config: ArcFaceConfig | None = None,
        allow_incomplete: bool = False,
        use_native: bool = True,
        threads: int | None = None,
        tile_samples: int | None = None,
    ) -> None:
        self.config = config or ArcFaceConfig()
        self.allow_incomplete = bool(allow_incomplete)
        self.use_native = bool(use_native)
        self.threads = threads
        self.tile_samples = tile_samples
        if bank is None:
            if shards is None:
                raise ShapeError("shards or bank is required")
            bank = build_bank(
                shards,
                expected_classes=num_classes,
                dim=dim,
                strict=not self.allow_incomplete,
            )
        self.bank = bank

    def restore(
        self,
        shards: Iterable[Any],
        *,
        num_classes: int | None = None,
        dim: int | None = None,
    ) -> ClassBank:
        self.bank = build_bank(
            shards,
            expected_classes=num_classes,
            dim=dim,
            strict=not self.allow_incomplete,
        )
        return self.bank

    @property
    def coverage(self) -> CoverageReport:
        return self.bank.coverage

    @property
    def class_counts(self) -> tuple[int, ...]:
        return self.bank.coverage.shard_class_counts

    def train_step(
        self,
        embeddings: Sequence[Any],
        labels: Sequence[int],
        *,
        config: ArcFaceConfig | None = None,
        use_native: bool | None = None,
        threads: int | None = None,
        tile_samples: int | None = None,
    ) -> ArcFaceResult:
        active = config or self.config
        target_labels = _labels(labels)
        n = len(target_labels)
        dim = self.bank.dim
        flat_embeddings = _double_array(embeddings)
        if len(flat_embeddings) != n * dim:
            raise ShapeError(
                f"embeddings contain {len(flat_embeddings)} values, "
                f"expected {n} x {dim}"
            )
        counts = [0] * self.bank.expected_classes
        target_rows = array.array("q")
        for label in target_labels:
            if label < 0 or label >= self.bank.expected_classes:
                raise LabelOutOfRangeError(
                    f"label {label} outside 0..{self.bank.expected_classes - 1}"
                )
            counts[label] += 1
            target_rows.append(self.bank.target_row(label))

        total_start = time.perf_counter()
        verify_start = time.perf_counter()
        coverage = self.bank.verify()
        verification_seconds = time.perf_counter() - verify_start
        coverage = _coverage_with_counts(coverage, counts)
        native_requested = self.use_native if use_native is None else bool(use_native)
        use_fast = bool(native_requested and NATIVE_AVAILABLE)
        worker_count = _resolve_threads(self.threads if threads is None else threads)
        requested_tile = self.tile_samples if tile_samples is None else tile_samples
        if requested_tile is None:
            actual_tile = n // 16 if n >= 16 else 0
        else:
            actual_tile = max(0, min(int(requested_tile), n // 16))
        compute_start = time.perf_counter()

        if use_fast:
            output = compute_native(
                flat_embeddings,
                dim,
                [shard.weights for shard in self.bank.shards],
                self.bank.row_offsets,
                self.bank.canonical_norms,
                target_rows,
                scale=active.scale,
                margin=active.margin,
                eps=active.eps,
                normalize=active.normalize,
                easy_margin=active.easy_margin,
                grad_scale=(
                    1.0 / n if active.reduction == "mean" and n else 1.0
                ),
                tile_samples=actual_tile,
                threads=worker_count,
            )
            target_angles = output.target_angles
            target_cosines = output.target_cosines
            target_margin_cosines = output.target_margin_cosines
            target_logits = output.target_logits
            sample_losses = output.sample_losses
            grad_target_cosines = output.grad_target_cosines
            geometric_target_gradients = True
            grad_embeddings = output.grad_embeddings
            grad_shards = output.grad_weights_by_shard
            grad_weights = _assemble_weight_gradients(self.bank, grad_shards)
            scratch_bytes = output.scratch_bytes
        else:
            weights = self.bank.densify_weights()
            reference = full_vocab_reference(
                flat_embeddings,
                target_labels,
                weights,
                num_classes=self.bank.expected_classes,
                dim=dim,
                config=active,
            )
            target_angles = reference.target_angles
            target_cosines = reference.target_cosines
            target_margin_cosines = reference.target_margin_cosines
            target_logits = reference.target_logits
            sample_losses = reference.sample_losses
            grad_target_cosines = reference.grad_target_cosines
            geometric_target_gradients = False
            grad_embeddings = reference.grad_embeddings
            grad_weights = reference.grad_weights
            grad_shards = _split_weight_gradients(self.bank, grad_weights)
            scratch_bytes = len(weights) * 8 + len(flat_embeddings) * 8
        compute_seconds = time.perf_counter() - compute_start
        total_seconds = time.perf_counter() - total_start
        loss_sum = math.fsum(sample_losses)
        loss = (
            loss_sum / n
            if active.reduction == "mean" and n
            else loss_sum
        )
        if geometric_target_gradients:
            grad_scale = 1.0 / n if active.reduction == "mean" and n else 1.0
            for sample in range(n):
                grad_target_cosines[sample] = (
                    (math.exp(-sample_losses[sample]) - 1.0)
                    * active.scale
                    * grad_target_cosines[sample]
                    * grad_scale
                )
        full_logits_bytes = n * self.bank.expected_classes * 8
        verification_bytes = coverage.verification_bytes
        extra_bytes = scratch_bytes + verification_bytes
        extra_fraction = (
            extra_bytes / full_logits_bytes if full_logits_bytes else 0.0
        )
        stats = RunStats(
            native=use_fast,
            threads=worker_count if use_fast else 1,
            tile_samples=actual_tile if use_fast else 0,
            full_logits_bytes=full_logits_bytes,
            scratch_bytes=scratch_bytes,
            verification_bytes=verification_bytes,
            extra_bytes=extra_bytes,
            extra_fraction=extra_fraction,
            verification_seconds=verification_seconds,
            compute_seconds=compute_seconds,
            total_seconds=total_seconds,
            complete_coverage=coverage.complete,
            samples=n,
        )
        return ArcFaceResult(
            target_angles=target_angles,
            target_cosines=target_cosines,
            target_margin_cosines=target_margin_cosines,
            target_logits=target_logits,
            sample_losses=sample_losses,
            loss=loss,
            loss_sum=loss_sum,
            class_counts=coverage.sample_counts,
            shard_class_counts=coverage.shard_class_counts,
            coverage=coverage,
            grad_embeddings=grad_embeddings,
            grad_weights=grad_weights,
            grad_weights_by_shard=grad_shards,
            grad_target_cosines=grad_target_cosines,
            stats=stats,
            metadata={
                "samples": n,
                "dim": dim,
                "classes": self.bank.expected_classes,
                "reduction": active.reduction,
                "scale": active.scale,
                "margin": active.margin,
            },
        )

    def __call__(
        self,
        embeddings: Sequence[Any],
        labels: Sequence[int],
        **kwargs: Any,
    ) -> ArcFaceResult:
        return self.train_step(embeddings, labels, **kwargs)


def _target_derivative(cosine: float, config: ArcFaceConfig) -> float:
    z = min(max(cosine, -1.0 + config.eps), 1.0 - config.eps)
    sine = math.sqrt(max(0.0, 1.0 - z * z))
    if config.easy_margin:
        angle = math.acos(z)
        if angle + config.margin > math.pi:
            return 1.0
    return (
        math.cos(config.margin) * sine + z * math.sin(config.margin)
    ) / sine


def sharded_arcface(
    embeddings: Sequence[Any],
    labels: Sequence[int],
    shards: Iterable[Any] | Mapping[str, Any] | None = None,
    *,
    bank: ClassBank | None = None,
    num_classes: int | None = None,
    dim: int | None = None,
    config: ArcFaceConfig | None = None,
    allow_incomplete: bool = False,
    use_native: bool = True,
    threads: int | None = None,
    tile_samples: int | None = None,
) -> ArcFaceResult:
    """One exact class-sharded ArcFace forward/backward request."""

    if bank is None:
        if shards is None:
            raise ShapeError("shards or bank is required")
        if isinstance(shards, Mapping):
            if shards.get("format") == "arcface-class-bank-v1":
                bank = ClassBank.from_snapshot(
                    shards, strict=not allow_incomplete
                )
            elif "shards" in shards:
                bank = build_bank(
                    shards["shards"],
                    expected_classes=(
                        int(shards["expected_classes"])
                        if "expected_classes" in shards
                        else num_classes
                    ),
                    dim=int(shards["dim"]) if "dim" in shards else dim,
                    strict=not allow_incomplete,
                )
            else:
                raise ShapeError("unrecognized shard collection mapping")
        else:
            bank = build_bank(
                shards,
                expected_classes=num_classes,
                dim=dim,
                strict=not allow_incomplete,
            )
    trainer = ArcFaceTrainer(
        bank=bank,
        config=config,
        allow_incomplete=allow_incomplete,
        use_native=use_native,
        threads=threads,
        tile_samples=tile_samples,
    )
    return trainer.train_step(embeddings, labels)


arcface_sharded_loss = sharded_arcface
sharded_arcface_forward_backward = sharded_arcface
arcface_forward_backward = sharded_arcface
arcface_loss = sharded_arcface
sharded_loss = sharded_arcface
ShardedArcFace = ArcFaceTrainer
ShardedArcFaceTrainer = ArcFaceTrainer
ArcFaceSharded = ArcFaceTrainer
