"""JSON command-line interface for the responsibility kernel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core import (
    DEFAULT_COVARIANCE_FLOOR,
    DEFAULT_EMPTY_WEIGHT_FLOOR,
    compute_responsibilities,
    compute_shards,
    run_em,
    run_em_shards,
)


def _load_input(path: str) -> dict[str, Any]:
    if path == "-":
        payload = json.load(sys.stdin)
    else:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")
    return payload


def _common_options(payload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    backend = args.backend if args.backend is not None else payload.get("backend", "auto")
    covariance_floor = (
        args.covariance_floor
        if args.covariance_floor is not None
        else payload.get("covariance_floor", DEFAULT_COVARIANCE_FLOOR)
    )
    return {
        "backend": str(backend),
        "covariance_floor": float(covariance_floor),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gmm-responsibility",
        description="Exact Gaussian-mixture responsibilities with stable identities.",
    )
    parser.add_argument("input", help="JSON input path, or - for stdin")
    parser.add_argument("-o", "--output", default="-", help="JSON output path, or - for stdout")
    parser.add_argument("--iterations", type=int, default=None, help="run this many E/M steps")
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "python"),
        default=None,
        help="numerical backend (default: input field or auto)",
    )
    parser.add_argument(
        "--covariance-floor",
        type=float,
        default=None,
        help="stabilization floor for degenerate covariance repair",
    )
    parser.add_argument(
        "--empty-policy",
        choices=("freeze", "floor_weight"),
        default=None,
        help="policy for components with zero current-round mass",
    )
    parser.add_argument(
        "--empty-weight-floor",
        type=float,
        default=None,
        help="minimum retained weight under floor_weight policy",
    )
    parser.add_argument(
        "--no-responsibilities",
        action="store_true",
        help="omit the responsibility matrix from output",
    )
    parser.add_argument(
        "--step-responsibilities",
        action="store_true",
        help="include responsibilities in every trajectory step",
    )
    parser.add_argument(
        "--flat-responsibilities",
        action="store_true",
        help="also emit the responsibility matrix row-major flat",
    )
    parser.add_argument("--compact", action="store_true", help="emit compact JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = _load_input(args.input)
    if "components" not in payload:
        raise ValueError("input is missing components")
    components = payload["components"]
    options = _common_options(payload, args)
    iterations = args.iterations
    if iterations is None:
        iterations = int(payload.get("iterations", 0))

    if "shards" in payload:
        if iterations > 0:
            trajectory = run_em_shards(
                payload["shards"],
                components,
                iterations=iterations,
                empty_policy=(
                    args.empty_policy
                    if args.empty_policy is not None
                    else payload.get("empty_policy", "freeze")
                ),
                empty_weight_floor=(
                    args.empty_weight_floor
                    if args.empty_weight_floor is not None
                    else payload.get("empty_weight_floor", DEFAULT_EMPTY_WEIGHT_FLOOR)
                ),
                **options,
            )
            output = trajectory.to_dict(
                include_responsibilities=not args.no_responsibilities,
                include_step_responsibilities=args.step_responsibilities,
                include_flat_responsibilities=args.flat_responsibilities,
            )
        else:
            result = compute_shards(payload["shards"], components, **options)
            output = result.to_dict(
                include_responsibilities=not args.no_responsibilities,
                include_flat_responsibilities=args.flat_responsibilities,
            )
    elif iterations > 0:
        trajectory = run_em(
            payload.get("samples", []),
            components,
            iterations=iterations,
            sample_ids=payload.get("sample_ids"),
            empty_policy=(
                args.empty_policy
                if args.empty_policy is not None
                else payload.get("empty_policy", "freeze")
            ),
            empty_weight_floor=(
                args.empty_weight_floor
                if args.empty_weight_floor is not None
                else payload.get("empty_weight_floor", DEFAULT_EMPTY_WEIGHT_FLOOR)
            ),
            **options,
        )
        output = trajectory.to_dict(
            include_responsibilities=not args.no_responsibilities,
            include_step_responsibilities=args.step_responsibilities,
            include_flat_responsibilities=args.flat_responsibilities,
        )
    else:
        result = compute_responsibilities(
            payload.get("samples", []),
            components,
            sample_ids=payload.get("sample_ids"),
            **options,
        )
        output = result.to_dict(
            include_responsibilities=not args.no_responsibilities,
            include_flat_responsibilities=args.flat_responsibilities,
        )

    text = json.dumps(
        output,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":") if args.compact else None,
    )
    if args.output == "-":
        sys.stdout.write(text)
        sys.stdout.write("\n")
    else:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
