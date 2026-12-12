"""Command-line interface for PMF shard training and recovery."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .engine import PMFTrainer
from .inputs import expand_shard_inputs, read_rating_file
from .types import PMFConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pmf-train", description="Train a versioned PMF model from rating shards")
    parser.add_argument("inputs", nargs="*", help="JSONL, JSON, CSV/TSV files or shard directories")
    parser.add_argument("--output-dir", default="artifacts/pmf-train", help="Directory for trajectories, factors, and checkpoints")
    parser.add_argument("--resume", default=None, help="Load a PMF checkpoint before replaying inputs")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--factor-reg", type=float, default=0.02)
    parser.add_argument("--bias-reg", type=float, default=0.02)
    parser.add_argument("--init-scale", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--global-mean", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=1, help="One ingestion pass plus deterministic extra epochs")
    parser.add_argument("--no-native", action="store_true", help="Force the pure-Python float64 kernel")
    parser.add_argument("--no-events", action="store_true", help="Do not write per-rating trajectory JSONL")
    parser.add_argument("--no-event-factors", action="store_true", help="Omit factor vectors from trajectory events")
    parser.add_argument("--no-checkpoint-every-shard", action="store_true", help="Write only the final checkpoint")
    parser.add_argument("--sort-shards", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--demo", action="store_true", help="Run a small deterministic in-memory demonstration")
    return parser


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def demo_records() -> list[tuple[str, str, float]]:
    records: list[tuple[str, str, float]] = []
    for user in range(24):
        for item in range(18):
            latent = ((user * 7 + item * 11) % 13) - 6
            rating = 3.0 + 0.18 * latent + 0.08 * ((user + item) % 5)
            records.append((f"u{user:03d}", f"i{item:03d}", round(max(0.5, min(5.0, rating)), 6)))
    records.append(("u000", "i000", records[0][2]))
    records.append(("", "i001", 3.0))
    records.append(("u001", "", 3.0))
    return records


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = PMFConfig(
        rank=args.rank,
        learning_rate=args.learning_rate,
        factor_regularization=args.factor_reg,
        bias_regularization=args.bias_reg,
        init_scale=args.init_scale,
        seed=args.seed,
        global_mean=args.global_mean,
        use_native=not args.no_native,
    )
    trainer = PMFTrainer(config)
    event_path = output_dir / "trajectory.jsonl" if not args.no_events else None
    event_handle = event_path.open("w", encoding="utf-8") if event_path else None
    started = time.perf_counter()
    try:
        sink = None
        if event_handle is not None:
            def sink(event: dict[str, Any]) -> None:
                event_handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        report = trainer.apply_records(
            demo_records(),
            shard_id="demo",
            include_factors=not args.no_event_factors,
            event_sink=sink,
            checkpoint_path=output_dir / "checkpoint.json",
        )
        if args.epochs > 1:
            trainer.run_extra_epochs(args.epochs - 1, event_sink=sink)
        trainer.save_checkpoint(output_dir / "checkpoint.json")
    finally:
        if event_handle is not None:
            event_handle.close()
    elapsed = time.perf_counter() - started
    return finalize_run(args, trainer, [report], output_dir, elapsed, event_path, [])


def finalize_run(
    args: argparse.Namespace,
    trainer: PMFTrainer,
    reports: Sequence[Any],
    output_dir: Path,
    elapsed: float,
    event_path: Path | None,
    input_paths: list[Path],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = trainer.snapshot()
    write_json(output_dir / "factors.json", snapshot.to_dict(include_factors=True))
    with (output_dir / "entity_versions.jsonl").open("w", encoding="utf-8") as handle:
        for entity in snapshot.users:
            handle.write(json.dumps(entity.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
        for entity in snapshot.items:
            handle.write(json.dumps(entity.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
    write_json(output_dir / "objective.json", snapshot.objective.to_dict())
    write_json(output_dir / "shard-reports.json", [report.to_dict() for report in reports])
    integrity = trainer.verify_integrity()
    summary = {
        "backend": trainer.backend,
        "elapsed_seconds": elapsed,
        "inputs": [str(path) for path in input_paths],
        "outputs": {
            "factors": str(output_dir / "factors.json"),
            "entity_versions": str(output_dir / "entity_versions.jsonl"),
            "objective": str(output_dir / "objective.json"),
            "shard_reports": str(output_dir / "shard-reports.json"),
            "checkpoint": str(output_dir / "checkpoint.json"),
            "trajectory": str(event_path) if event_path else None,
        },
        "counts": trainer.counts,
        "objective": snapshot.objective.to_dict(),
        "integrity": integrity,
        "config": trainer.config.to_dict(),
        "digest": snapshot.digest,
    }
    write_json(output_dir / "run-summary.json", summary)
    trainer.close()
    return summary


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = PMFConfig(
        rank=args.rank,
        learning_rate=args.learning_rate,
        factor_regularization=args.factor_reg,
        bias_regularization=args.bias_reg,
        init_scale=args.init_scale,
        seed=args.seed,
        global_mean=args.global_mean,
        use_native=not args.no_native,
    )
    if args.resume:
        trainer = PMFTrainer.load_checkpoint(args.resume)
    else:
        trainer = PMFTrainer(config)
    paths = expand_shard_inputs(args.inputs)
    if args.sort_shards:
        paths = sorted(paths, key=lambda path: str(path))
    event_path = output_dir / "trajectory.jsonl" if not args.no_events else None
    event_handle = event_path.open("w", encoding="utf-8") if event_path else None
    reports: list[Any] = []
    started = time.perf_counter()
    try:
        sink = None
        if event_handle is not None:
            def sink(event: dict[str, Any]) -> None:
                event_handle.write(
                    json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                )
                if trainer.counts["received"] % 10000 == 0:
                    event_handle.flush()
        for index, path in enumerate(paths):
            checkpoint_path = None
            if not args.no_checkpoint_every_shard or index == len(paths) - 1:
                checkpoint_path = output_dir / "checkpoint.json"
            report = trainer.apply_records(
                read_rating_file(path),
                shard_id=path.stem,
                path=str(path),
                include_factors=not args.no_event_factors,
                event_sink=sink,
                checkpoint_path=checkpoint_path,
            )
            reports.append(report)
        if args.epochs > 1:
            trainer.run_extra_epochs(args.epochs - 1, event_sink=sink)
        trainer.save_checkpoint(output_dir / "checkpoint.json")
    finally:
        if event_handle is not None:
            event_handle.flush()
            event_handle.close()
    elapsed = time.perf_counter() - started
    return finalize_run(args, trainer, reports, output_dir, elapsed, event_path, paths)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.demo:
            summary = run_demo(args)
        elif args.inputs:
            summary = run_train(args)
        else:
            print("error: provide input shards or use --demo", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"pmf-train failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "ok": summary["integrity"]["ok"],
        "backend": summary["backend"],
        "counts": summary["counts"],
        "objective": summary["objective"],
        "output_dir": args.output_dir,
    }, ensure_ascii=False, indent=2))
    return 0 if summary["integrity"]["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
