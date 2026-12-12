"""Command-line entry point for JSON/JSONL quantile batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .benchmark import main as benchmark_main
from .core import quantile_loss_batch
from .stream import QuantileBatch, QuantileLossStream, load_checkpoint


def _load_batch_documents(input_path: str | Path) -> list[dict[str, Any]]:
    path = Path(input_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        documents = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL on line {line_number}: {exc}") from exc
        return documents

    document = json.loads(text)
    if isinstance(document, dict) and isinstance(document.get("batches"), list):
        return list(document["batches"])
    if isinstance(document, list):
        return list(document)
    if isinstance(document, dict):
        return [document]
    raise ValueError("input JSON must be a batch object, batch list or batches object")


def _batch_from_document(
    document: dict[str, Any],
    index: int,
    default_quantiles: list[float] | None,
    default_policy: str,
) -> tuple[QuantileBatch, str]:
    quantiles = document.get("quantiles", default_quantiles)
    if quantiles is None:
        raise ValueError(f"batch {index}: quantiles are required")
    batch_id = str(document.get("batch_id", f"batch-{index:04d}"))
    return (
        QuantileBatch(
            batch_id=batch_id,
            predictions=document["predictions"],
            targets=document["targets"],
            quantiles=quantiles,
            sample_ids=document.get("sample_ids"),
        ),
        str(document.get("boundary_policy", default_policy)),
    )


def run_loss_command(args: argparse.Namespace) -> int:
    documents = _load_batch_documents(args.input)
    default_quantiles = (
        [float(value) for value in args.quantiles.split(",")]
        if args.quantiles
        else None
    )
    default_policy = args.boundary_policy or "zero"
    if args.checkpoint_dir:
        checkpoint = Path(args.checkpoint_dir) / "quantile-regression-checkpoint.json"
        stream = (
            load_checkpoint(checkpoint)
            if checkpoint.exists() and not args.restart
            else QuantileLossStream(
                boundary_policy=default_policy,
                checkpoint_dir=args.checkpoint_dir,
            )
        )
        outputs = []
        for index, document in enumerate(documents):
            batch, policy = _batch_from_document(
                document, index, default_quantiles, default_policy
            )
            if policy != stream.boundary_policy:
                raise ValueError(
                    "all batches in one checkpoint stream must use one boundary policy"
                )
            outcome = stream.process_batch(batch)
            payload = outcome.result.to_jsonable()
            payload["stream_status"] = outcome.status
            payload["new_cell_count"] = outcome.new_cell_count
            payload["duplicate_cell_count"] = outcome.duplicate_cell_count
            outputs.append(payload)
    else:
        outputs = []
        for index, document in enumerate(documents):
            batch, policy = _batch_from_document(
                document, index, default_quantiles, default_policy
            )
            result = quantile_loss_batch(
                batch.predictions,
                batch.targets,
                batch.quantiles,
                sample_ids=batch.sample_ids,
                boundary_policy=policy,
            )
            outputs.append(result.to_jsonable())

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".jsonl":
            with output_path.open("w", encoding="utf-8") as handle:
                for payload in outputs:
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        else:
            output_path.write_text(
                json.dumps(outputs if len(outputs) != 1 else outputs[0],
                           ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
        print(f"wrote {len(outputs)} batch result(s) to {output_path}")
    else:
        print(json.dumps(outputs if len(outputs) != 1 else outputs[0],
                         ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m quantile_regression",
        description="Multi-quantile pinball loss, directions, gradients and update IDs",
    )
    subparsers = parser.add_subparsers(dest="command")

    loss_parser = subparsers.add_parser("loss", help="process a JSON or JSONL batch file")
    loss_parser.add_argument("--input", required=True)
    loss_parser.add_argument("--output", default=None)
    loss_parser.add_argument("--quantiles", default=None, help="comma-separated fallback")
    loss_parser.add_argument(
        "--boundary-policy",
        choices=("zero", "left", "right"),
        default=None,
        help="default tie convention; a batch document may override it",
    )
    loss_parser.add_argument("--checkpoint-dir", default=None)
    loss_parser.add_argument("--restart", action="store_true",
                             help="ignore an existing checkpoint")
    loss_parser.set_defaults(handler=run_loss_command)

    benchmark_parser = subparsers.add_parser("benchmark", help="run throughput/memory gate")
    benchmark_parser.add_argument("--samples", type=int, default=200_000)
    benchmark_parser.add_argument("--quantiles", type=int, default=8)
    benchmark_parser.add_argument("--rounds", type=int, default=5)
    benchmark_parser.add_argument("--seed", type=int, default=20261212)
    benchmark_parser.add_argument("--json-out", default=None)
    benchmark_parser.add_argument("--check", action="store_true")
    benchmark_parser.set_defaults(handler=lambda args: benchmark_main([
        "--samples", str(args.samples),
        "--quantiles", str(args.quantiles),
        "--rounds", str(args.rounds),
        "--seed", str(args.seed),
        *(["--json-out", args.json_out] if args.json_out else []),
        *(["--check"] if args.check else []),
    ]))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
