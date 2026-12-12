"""JSON/JSONL command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import run_benchmark, write_report
from .core import dice_loss
from .sharded import dice_loss_sharded


def _load(path: str) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _dense_batch(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    predictions = np.asarray(payload["predictions"], dtype=np.float64)
    targets = np.asarray(payload["targets"], dtype=np.float64)
    if predictions.ndim == 2:
        predictions = predictions[None, ...]
        targets = targets[None, ...]
    ids = payload.get("image_ids")
    if ids is not None and len(ids) == 1:
        ids = list(ids)
    return predictions, targets, ids, payload.get("valid")


def _images_batch(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    images = payload["images"]
    predictions = np.stack(
        [np.asarray(image["predictions"], dtype=np.float64) for image in images]
    )
    targets = np.stack(
        [np.asarray(image["targets"], dtype=np.float64) for image in images]
    )
    ids = [str(image.get("image_id", f"image-{index:06d}")) for index, image in enumerate(images)]
    if all(image.get("valid") is not None for image in images):
        valid = np.stack(
            [np.asarray(image["valid"], dtype=bool) for image in images]
        )
    else:
        valid = None
    return predictions, targets, ids, valid


def _write_jsonl(path: str, result: Any, include_gradients: bool) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for index, record in enumerate(result.records()):
            if include_gradients:
                gradient = result.gradients[index]
                record["gradient_shape"] = list(gradient.shape)
                record["spatial_gradient"] = gradient.reshape(-1).tolist()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _loss_command(args: argparse.Namespace) -> int:
    payload = _load(args.input)
    if isinstance(payload, list):
        payload = {"shards": payload}
    if not isinstance(payload, dict):
        raise ValueError("input must be a JSON object or a JSONL shard list")

    options = {
        "smooth": float(payload.get("smooth", args.smooth)),
        "from_logits": bool(payload.get("from_logits", args.from_logits)),
        "empty_target_policy": str(
            payload.get("empty_target_policy", args.empty_target_policy)
        ),
        "ignore_index": payload.get("ignore_index"),
    }
    if "shards" in payload:
        result = dice_loss_sharded(
            payload["shards"],
            require_complete=bool(payload.get("require_complete", True)),
            **options,
        )
    else:
        if "images" in payload:
            predictions, targets, image_ids, valid = _images_batch(payload)
        else:
            predictions, targets, image_ids, valid = _dense_batch(payload)
        result = dice_loss(
            predictions,
            targets,
            image_ids=image_ids,
            valid=valid,
            **options,
        )

    if args.output.endswith(".jsonl"):
        _write_jsonl(args.output, result, not args.no_gradients)
    else:
        output = result.to_jsonable(include_gradients=not args.no_gradients)
        Path(args.output).write_text(
            json.dumps(output, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


def _benchmark_command(args: argparse.Namespace) -> int:
    report = run_benchmark(args.images, args.spatial, args.rounds)
    write_report(report, args.json_out)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed or not args.check else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="segmentation-loss")
    commands = parser.add_subparsers(dest="command", required=True)

    loss = commands.add_parser("loss", help="evaluate dense or sharded images")
    loss.add_argument("--input", required=True)
    loss.add_argument("--output", required=True)
    loss.add_argument("--smooth", type=float, default=1.0)
    loss.add_argument("--from-logits", action="store_true")
    loss.add_argument(
        "--empty-target-policy", choices=("zero", "smooth"), default="zero"
    )
    loss.add_argument("--no-gradients", action="store_true")
    loss.set_defaults(handler=_loss_command)

    bench = commands.add_parser("benchmark", help="run accuracy and speed gates")
    bench.add_argument("--images", type=int, default=2_048)
    bench.add_argument("--spatial", type=int, default=256)
    bench.add_argument("--rounds", type=int, default=3)
    bench.add_argument("--json-out", default="artifacts/benchmark-report.json")
    bench.add_argument("--check", action="store_true")
    bench.set_defaults(handler=_benchmark_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"segmentation-loss: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
