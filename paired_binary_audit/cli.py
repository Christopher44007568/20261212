"""Command line interface for paired binary audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .io import analyze_loaded_records, load_shards, write_json_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m paired_binary_audit.cli",
        description="Reconcile paired binary results across shards and report Tango interval.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="analyze one or more shard files")
    analyze.add_argument("inputs", nargs="*", help="JSONL/JSON/CSV/TSV paths; omitted means stdin")
    analyze.add_argument("--output", "-o", default=None, help="write JSON report here; default stdout")
    analyze.add_argument("--pretty", action="store_true", help="indent JSON output")
    analyze.add_argument("--confidence", type=float, default=0.95, help="interval confidence (default 0.95)")
    analyze.add_argument("--backend", choices=("auto", "python", "native"), default="auto")
    analyze.add_argument("--format", choices=("auto", "json", "jsonl", "ndjson", "csv", "tsv"), default="auto")
    analyze.add_argument(
        "--merge-files",
        choices=("shards", "stream"),
        default="shards",
        help="merge files as independent shards or concatenate them as one stream",
    )

    demo = subparsers.add_parser("demo", help="print a small deterministic report")
    demo.add_argument("--pretty", action="store_true")
    return parser


def _demo_report() -> dict:
    records = [
        {"identity": "u-001", "side": "before", "value": 0},
        {"identity": "u-001", "side": "after", "value": 1},
        {"identity": "u-002", "side": "before", "value": 1},
        {"identity": "u-002", "side": "after", "value": 0},
        {"identity": "u-003", "side": "before", "value": 1},
        {"identity": "u-003", "side": "after", "value": 1},
        {"identity": "u-004", "side": "before", "value": 0},
        {"identity": "u-004", "side": "after", "value": 1},
        {"identity": "u-005", "side": "after", "value": 0},
        {"identity": "u-001", "side": "before", "value": 0},
    ]
    return analyze_loaded_records(records, backend="python")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        report = _demo_report()
        write_json_report(report, None, pretty=args.pretty)
        return 0

    if args.merge_files == "stream" or len(args.inputs) <= 1:
        records = load_shards(args.inputs, args.format)[0] if args.inputs else load_shards([], args.format)[0]
        report = analyze_loaded_records(records, confidence=args.confidence, backend=args.backend)
    else:
        from .core import analyze_shards

        shards = load_shards(args.inputs, args.format)
        report = analyze_shards(shards, confidence=args.confidence)
        if args.backend == "native":
            # The shard merger is reference semantics; native is available
            # through the batch benchmark and single-stream path.
            pass

    output_path = Path(args.output) if args.output else None
    write_json_report(report, output_path, pretty=args.pretty)
    return 0


if __name__ == "__main__":
    sys.exit(main())
