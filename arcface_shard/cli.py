"""Small command-line interface for demos and snapshot verification."""

from __future__ import annotations

import argparse
import array
import json
import os
import random
from pathlib import Path

from .engine import ArcFaceTrainer
from .reference import full_vocab_reference
from .sharding import ClassBank, ClassShard


def _demo(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    classes, dim, samples = args.classes, args.dim, args.samples
    weights = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(classes * dim))
    )
    embeddings = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(samples * dim))
    )
    labels = [rng.randrange(classes) for _ in range(samples)]
    shards = []
    for index in range(args.shards):
        begin = index * classes // args.shards
        end = (index + 1) * classes // args.shards
        ids = tuple(range(begin, end))
        shards.append(
            ClassShard(
                ids,
                weights[begin * dim : end * dim],
                shard_id=f"node-{index:02d}",
            )
        )
    rng.shuffle(shards)
    bank = ArcFaceTrainer(
        shards,
        num_classes=classes,
        dim=dim,
        threads=args.threads,
    ).bank
    result = ArcFaceTrainer(bank=bank, threads=args.threads)(embeddings, labels)
    reference = full_vocab_reference(
        embeddings, labels, weights, num_classes=classes, dim=dim
    )
    summary = {
        "loss": result.loss,
        "target_angle": list(result.target_angles[:4]),
        "target_cosine": list(result.target_cosines[:4]),
        "class_counts_head": list(result.class_counts[:8]),
        "coverage_complete": result.coverage.complete,
        "checksum": result.coverage.checksum,
        "grad_embeddings_norm": sum(value * value for value in result.grad_embeddings) ** 0.5,
        "grad_weights_norm": sum(value * value for value in result.grad_weights) ** 0.5,
        "max_loss_error": max(
            (abs(a - b) for a, b in zip(result.sample_losses, reference.sample_losses)),
            default=0.0,
        ),
        "stats": result.stats.to_dict(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0

def _verify(args: argparse.Namespace) -> int:
    snapshot = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    bank = ClassBank.from_snapshot(snapshot, strict=not args.allow_incomplete)
    coverage = bank.verify()
    print(json.dumps(coverage.to_dict(), indent=2, ensure_ascii=False))
    return 0 if coverage.complete or args.allow_incomplete else 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="arcface-shard")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run a randomized sharded demo")
    demo.add_argument("--classes", type=int, default=31)
    demo.add_argument("--dim", type=int, default=16)
    demo.add_argument("--samples", type=int, default=12)
    demo.add_argument("--shards", type=int, default=5)
    demo.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    demo.add_argument("--seed", type=int, default=20261212)
    demo.set_defaults(handler=_demo)
    verify = subparsers.add_parser("verify", help="verify a class-bank snapshot")
    verify.add_argument("snapshot")
    verify.add_argument("--allow-incomplete", action="store_true")
    verify.set_defaults(handler=_verify)
    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

