#!/usr/bin/env python3
"""Reproducible accuracy, throughput, and scratch-memory benchmark."""

from __future__ import annotations

import argparse
import array
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import arcface_shard as af


def make_data(classes: int, dim: int, samples: int, seed: int = 20261212):
    rng = random.Random(seed)
    weights = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(classes * dim))
    )
    embeddings = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(samples * dim))
    )
    labels = [rng.randrange(classes) for _ in range(samples)]
    return weights, embeddings, labels


def split_bank(weights, classes, dim, shards: int):
    shards = max(1, min(shards, classes))
    pieces = []
    for index in range(shards):
        begin = index * classes // shards
        end = (index + 1) * classes // shards
        ids = tuple(range(begin, end))
        rows = weights[begin * dim : end * dim]
        pieces.append(af.ClassShard(ids, rows, shard_id=f"node-{index:02d}"))
    return af.restore_shards(pieces, num_classes=classes, dim=dim)


def monolithic_bank(weights, classes, dim):
    return af.restore_shards(
        [af.ClassShard(tuple(range(classes)), weights, shard_id="single-node")],
        num_classes=classes,
        dim=dim,
    )


def max_diff(left, right):
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def measure(trainer, embeddings, labels, repeats):
    trainer(embeddings, labels)
    durations = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = trainer(embeddings, labels)
        durations.append(time.perf_counter() - start)
    assert result is not None
    return statistics.median(durations), result


def accuracy_check():
    classes, dim, samples = 19, 7, 15
    weights, embeddings, labels = make_data(classes, dim, samples, seed=71)
    rng = random.Random(72)
    ids = list(range(classes))
    rng.shuffle(ids)
    shards = []
    for index in range(0, classes, 4):
        chunk = sorted(ids[index : index + 4])
        rows = array.array("d")
        for class_id in chunk:
            rows.extend(weights[class_id * dim : (class_id + 1) * dim])
        shards.append(af.ClassShard(tuple(chunk), rows, shard_id=f"mixed-{index}"))
    rng.shuffle(shards)
    bank = af.restore_shards(shards, num_classes=classes, dim=dim)
    result = af.ArcFaceTrainer(bank=bank, threads=min(4, os.cpu_count() or 1))(
        embeddings, labels
    )
    reference = af.full_vocab_reference(
        embeddings,
        labels,
        weights,
        num_classes=classes,
        dim=dim,
        high_precision=True,
        precision=70,
    )
    errors = {
        "target_angle": max_diff(result.target_angles, reference.target_angles),
        "target_cosine": max_diff(result.target_cosines, reference.target_cosines),
        "target_margin_cosine": max_diff(
            result.target_margin_cosines, reference.target_margin_cosines
        ),
        "sample_loss": max_diff(result.sample_losses, reference.sample_losses),
        "grad_embeddings": max_diff(
            result.grad_embeddings, reference.grad_embeddings
        ),
        "grad_weights": max_diff(result.grad_weights, reference.grad_weights),
        "grad_target_cosines": max_diff(
            result.grad_target_cosines, reference.grad_target_cosines
        ),
    }
    return {
        "shape": {"classes": classes, "dim": dim, "samples": samples},
        "max_abs_errors": errors,
        "max_error": max(errors.values()),
        "within_1e_6": max(errors.values()) < 1e-6,
    }


def missing_shard_check():
    classes, dim, samples = 12, 5, 4
    weights, embeddings, labels = make_data(classes, dim, samples, seed=73)
    partial = [
        af.ClassShard(tuple(range(0, 8)), weights[: 8 * dim], shard_id="partial")
    ]
    try:
        af.restore_shards(partial, num_classes=classes, dim=dim)
        rejected = False
    except af.IncompleteCoverageError:
        rejected = True
    result = af.sharded_arcface(
        embeddings,
        [0, 1, 2, 3],
        partial,
        num_classes=classes,
        dim=dim,
        allow_incomplete=True,
    )
    return {
        "strict_rejected": rejected,
        "missing_class_ids": list(result.coverage.missing_class_ids),
        "speed_target_valid": result.stats.speed_target_valid,
        "memory_target_valid": result.stats.memory_target_valid,
    }


def run(args):
    weights, embeddings, labels = make_data(args.classes, args.dim, args.samples)
    sharded = split_bank(weights, args.classes, args.dim, args.shards)
    monolithic = monolithic_bank(weights, args.classes, args.dim)
    workers = args.threads or max(1, min(8, os.cpu_count() or 1))
    baseline = af.ArcFaceTrainer(
        bank=monolithic, threads=1, tile_samples=args.tile
    )
    optimized = af.ArcFaceTrainer(
        bank=sharded, threads=workers, tile_samples=args.tile
    )
    baseline_seconds, baseline_result = measure(
        baseline, embeddings, labels, args.repeats
    )
    sharded_seconds, sharded_result = measure(
        optimized, embeddings, labels, args.repeats
    )
    baseline_throughput = args.samples / baseline_seconds
    sharded_throughput = args.samples / sharded_seconds
    speedup = sharded_throughput / baseline_throughput
    accuracy = accuracy_check()
    coverage = missing_shard_check()
    report = {
        "format": "arcface-class-sharded-benchmark-v1",
        "environment": {
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "native": af.NATIVE_AVAILABLE,
        },
        "shape": {
            "classes": args.classes,
            "dim": args.dim,
            "samples": args.samples,
            "shards": args.shards,
            "tile_samples": sharded_result.stats.tile_samples,
        },
        "baseline_single_node": {
            "threads": 1,
            "median_seconds": baseline_seconds,
            "samples_per_second": baseline_throughput,
            "extra_fraction": baseline_result.stats.extra_fraction,
        },
        "class_sharded": {
            "threads": workers,
            "median_seconds": sharded_seconds,
            "samples_per_second": sharded_throughput,
            "extra_bytes": sharded_result.stats.extra_bytes,
            "full_logits_bytes": sharded_result.stats.full_logits_bytes,
            "extra_fraction": sharded_result.stats.extra_fraction,
            "verification_seconds": sharded_result.stats.verification_seconds,
            "verification_items": sharded_result.coverage.verification_items,
        },
        "speedup": speedup,
        "speedup_at_least_1_4x": speedup >= 1.4,
        "extra_below_25_percent": sharded_result.stats.extra_fraction < 0.25,
        "accuracy": accuracy,
        "missing_shard": coverage,
        "coverage_complete": sharded_result.coverage.complete,
    }
    report["passed"] = all(
        (
            report["speedup_at_least_1_4x"],
            report["extra_below_25_percent"],
            accuracy["within_1e_6"],
            coverage["strict_rejected"],
            not coverage["speed_target_valid"],
            not coverage["memory_target_valid"],
            report["coverage_complete"],
        )
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--tile", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "benchmark-report.json",
    )
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.strict and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
