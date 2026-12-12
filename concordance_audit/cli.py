"""Command-line interface for concordance audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .audit import audit_records
from .engine import iter_comparable_pairs
from .errors import ConcordanceAuditError
from .identity import normalize_identities
from .io import parse_text, read_inputs, records_to_jsonl, write_json_atomic
from .model import ScoreDirection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="concordance-audit",
        description=(
            "Audit comparable survival pairs, Harrell-style index, exact counts "
            "and deterministic bootstrap interval."
        ),
    )
    parser.add_argument("inputs", nargs="*", help="CSV, JSON or JSONL cohort/shard files.")
    parser.add_argument("--input", action="append", default=[], help="Additional input file; may be repeated.")
    parser.add_argument("--stdin", action="store_true", help="Read one CSV, JSON or JSONL cohort from standard input.")
    parser.add_argument(
        "--direction",
        choices=[direction.value for direction in ScoreDirection],
        default=ScoreDirection.RISK.value,
        help="risk means higher score predicts earlier event; survival means higher score predicts later outcome.",
    )
    parser.add_argument("--tie-tolerance", type=float, default=0.0, help="Absolute score tie tolerance (default exact equality).")
    parser.add_argument(
        "--on-conflict",
        choices=["error", "first", "last", "quarantine"],
        default="error",
        help="Policy for incompatible repeated identities.",
    )
    ci_group = parser.add_mutually_exclusive_group()
    ci_group.add_argument("--ci", dest="compute_ci", action="store_true", help="Compute bootstrap interval (default).")
    ci_group.add_argument("--no-ci", dest="compute_ci", action="store_false", help="Skip bootstrap interval.")
    parser.set_defaults(compute_ci=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=50063)
    parser.add_argument("--output", help="Write the JSON report to this path as well as stdout.")
    parser.add_argument("--emit-pairs", help="Stream every comparable pair as JSONL to this path.")
    parser.add_argument("--checksum", action="store_true", help="Include a stable comparable-pair identity checksum.")
    parser.add_argument("--compact", action="store_true", help="Print compact JSON instead of indented JSON.")
    parser.add_argument("--version", action="version", version="concordance-audit 1.0.0")
    return parser


def _read_stdin_records():
    text = sys.stdin.read()
    return parse_text(text, source="<stdin>")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = [*args.inputs, *args.input]

    try:
        if paths:
            raw_records = read_inputs(paths)
        elif args.stdin or not sys.stdin.isatty():
            raw_records = _read_stdin_records()
        else:
            parser.error("No input files. Pass CSV/JSON/JSONL paths or use --stdin.")

        if args.bootstrap_samples < 0:
            raise ConcordanceAuditError("--bootstrap-samples must be non-negative")
        if not 0.0 < args.confidence < 1.0:
            raise ConcordanceAuditError("--confidence must be between 0 and 1")
        if args.tie_tolerance < 0:
            raise ConcordanceAuditError("--tie-tolerance must be non-negative")

        report = audit_records(
            raw_records,
            score_direction=args.direction,
            score_tie_tolerance=args.tie_tolerance,
            on_conflict=args.on_conflict,
            compute_interval=args.compute_ci,
            confidence_level=args.confidence,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.seed,
            include_pair_checksum=args.checksum,
        )

        if args.emit_pairs:
            ledger = normalize_identities(raw_records, on_conflict=args.on_conflict)
            pairs = (
                pair.to_dict()
                for pair in iter_comparable_pairs(
                    ledger.unique_records,
                    score_direction=args.direction,
                    score_tie_tolerance=args.tie_tolerance,
                )
            )
            emitted_count = records_to_jsonl(pairs, args.emit_pairs)
            report["pair_stream_path"] = str(Path(args.emit_pairs))
            report["emitted_pair_count"] = emitted_count
            if emitted_count != report["comparable_pairs"]:
                raise ConcordanceAuditError(
                    f"Pair stream count {emitted_count} != comparable count {report['comparable_pairs']}"
                )

        rendered = json.dumps(
            report,
            ensure_ascii=False,
            indent=None if args.compact else 2,
            allow_nan=False,
        )
        if args.output:
            write_json_atomic(args.output, report)
        print(rendered)
        return 0
    except ConcordanceAuditError as exc:
        error_payload = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(error_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        error_payload = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(error_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
