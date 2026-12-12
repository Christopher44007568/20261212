"""Command line interface for stable hierarchical clustering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .core import cluster
from .errors import HacError


def _read_json(path: str) -> Any:
    if path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(path: str) -> tuple[list[Any] | None, list[tuple[str, list[Any]]]]:
    source = sys.stdin if path == "-" else Path(path).open("r", encoding="utf-8")
    nodes: list[Any] | None = None
    shards: list[tuple[str, list[Any]]] = []
    try:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            if isinstance(item, dict) and "nodes" in item:
                nodes = list(item["nodes"])
                if "pairs" in item:
                    shards.append((item.get("shard_id", f"line_{line_number}"), item["pairs"]))
                continue
            if isinstance(item, dict) and "pairs" in item:
                shards.append((item.get("shard_id", f"line_{line_number}"), item["pairs"]))
                continue
            if isinstance(item, dict) and "shard" in item:
                shards.append((item.get("shard_id", f"line_{line_number}"), item["shard"]))
                continue
            if isinstance(item, list) and len(item) == 3:
                if not shards:
                    shards.append((f"line_{line_number}", []))
                shards[-1][1].append(item)
                continue
            raise ValueError(f"unsupported JSONL record on line {line_number}")
    finally:
        if source is not sys.stdin:
            source.close()
    return nodes, shards


def _payload_to_cluster(payload: Any, args: argparse.Namespace):
    options = {
        "conflict_tolerance": args.conflict_tolerance,
        "require_nonnegative": args.require_nonnegative,
    }
    if isinstance(payload, dict) and any(
        key in payload
        for key in ("nodes", "clusters", "pairs", "matrix", "condensed", "shards")
    ):
        nodes = payload.get("nodes")
        if args.nodes is not None:
            nodes = _read_json(args.nodes)
        clusters = payload.get("clusters")
        shards = payload.get("shards")
        if shards is not None:
            shard_ids = payload.get("shard_ids")
            return cluster(
                nodes,
                clusters=clusters,
                pairs=payload.get("pairs"),
                matrix=payload.get("matrix"),
                condensed=payload.get("condensed"),
                n=payload.get("n"),
                shards=shards,
                shard_ids=shard_ids,
                **options,
            )
        return cluster(
            nodes,
            clusters=clusters,
            pairs=payload.get("pairs"),
            matrix=payload.get("matrix"),
            condensed=payload.get("condensed"),
            n=payload.get("n"),
            **options,
        )
    if args.nodes is None:
        raise ValueError("nodes are required when the input is a bare pair list")
    return cluster(_read_json(args.nodes), pairs=payload, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stable-hac",
        description="Deterministic single-linkage hierarchical clustering",
    )
    parser.add_argument("input", nargs="?", default="-", help="JSON/JSONL input, or - for stdin")
    parser.add_argument("--format", choices=("json", "jsonl"), default=None)
    parser.add_argument("--nodes", help="JSON file containing leaf ids")
    parser.add_argument("--output", help="write the hierarchy JSON here")
    parser.add_argument("--pretty", action="store_true", help="indent JSON output")
    parser.add_argument("--no-levels", action="store_true", help="omit threshold levels")
    parser.add_argument("--cut", type=float, help="also print clusters at this height")
    parser.add_argument("--conflict-tolerance", type=float, default=0.0)
    parser.add_argument("--require-nonnegative", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        input_format = args.format
        if input_format is None and args.input != "-":
            input_format = "jsonl" if args.input.lower().endswith((".jsonl", ".ndjson")) else "json"
        input_format = input_format or "json"
        if input_format == "jsonl":
            nodes, shards = _read_jsonl(args.input)
            hierarchy = cluster(
                _read_json(args.nodes) if args.nodes else nodes,
                shards=[pairs for _, pairs in shards],
                shard_ids=[shard_id for shard_id, _ in shards],
                conflict_tolerance=args.conflict_tolerance,
                require_nonnegative=args.require_nonnegative,
            )
        else:
            hierarchy = _payload_to_cluster(_read_json(args.input), args)
        result = hierarchy.to_dict(include_levels=not args.no_levels)
        if args.cut is not None:
            result["cut"] = {
                "height": args.cut,
                "clusters": hierarchy.cut(args.cut),
            }
        text = json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if args.pretty else None,
            sort_keys=False,
        )
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            sys.stdout.write(text + "\n")
        return 0
    except (HacError, ValueError, OSError, json.JSONDecodeError) as exc:
        error = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
        sys.stderr.write(json.dumps(error, ensure_ascii=False) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

