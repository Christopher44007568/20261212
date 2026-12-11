"""Command-line entry point for run-segment auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core import RunAuditError, audit_chunked, audit_sequence, audit_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run-audit",
        description="Audit maximal runs and randomness of a binary event sequence.",
    )
    parser.add_argument(
        "bits",
        nargs="?",
        help="Binary bit string, for example 0100011101.",
    )
    parser.add_argument("--file", help="Read a text bit sequence or raw event bytes.")
    parser.add_argument(
        "--raw-events",
        action="store_true",
        help="Treat file bytes as one event per byte using 0/1 or ASCII 0/1 encoding.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Read a JSON array or an object containing bits/sequence from --file or stdin.",
    )
    parser.add_argument(
        "--chunks-json",
        action="store_true",
        help="Read a JSON array of batches, where each batch is a bit string or 0/1 array.",
    )
    parser.add_argument("--chunk-size", type=int, help="Split the sequence into fixed chunks.")
    parser.add_argument("--alpha", type=float, default=0.01, help="Long-run union-bound alpha.")
    parser.add_argument(
        "--max-run-length",
        type=int,
        default=None,
        help="Flag every run at least this long, disabling the automatic threshold.",
    )
    parser.add_argument(
        "--significance",
        type=float,
        default=0.05,
        help="Runs-test significance level.",
    )
    return parser


def _load_json_payload(path: str | None) -> Any:
    text = Path(path).read_text(encoding="utf-8") if path else sys.stdin.read()
    return json.loads(text)


def _options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "long_run_alpha": args.alpha,
        "long_run_limit": args.max_run_length,
        "significance_level": args.significance,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        options = _options(args)

        if args.chunks_json:
            payload = _load_json_payload(args.file)
            if not isinstance(payload, list):
                raise RunAuditError("--chunks-json expects a JSON array of batches")
            result = audit_chunked(payload, **options)
        elif args.json:
            payload = _load_json_payload(args.file)
            if isinstance(payload, dict):
                payload = payload.get("bits") or payload.get("sequence")
            if payload is None:
                raise RunAuditError("JSON payload must contain a bit array or bits string")
            if args.chunk_size:
                result = audit_split(payload, args.chunk_size, **options)
            else:
                result = audit_sequence(payload, **options)
        elif args.file:
            path = Path(args.file)
            if args.raw_events:
                sequence: Any = path.read_bytes()
            else:
                sequence = "".join(path.read_text(encoding="utf-8").split())
            if args.chunk_size:
                result = audit_split(sequence, args.chunk_size, **options)
            else:
                result = audit_sequence(sequence, **options)
        elif args.bits is not None:
            if args.chunk_size:
                result = audit_split(args.bits, args.chunk_size, **options)
            else:
                result = audit_sequence(args.bits, **options)
        else:
            sequence = "".join(sys.stdin.read().split())
            if not sequence:
                raise RunAuditError("no binary events provided")
            if args.chunk_size:
                result = audit_split(sequence, args.chunk_size, **options)
            else:
                result = audit_sequence(sequence, **options)

        print(result.to_json())
        return 0
    except (RunAuditError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
