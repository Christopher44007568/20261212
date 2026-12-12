"""Command-line interface for JSON workflows and native benchmark runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from . import Spline, SplineError, version


ROOT = Path(__file__).resolve().parent.parent
NATIVE_BENCH = ROOT / "build" / "bench_cubic_spline"


def _read_json(path: str) -> dict[str, Any]:
    if path == "-":
        value = json.load(sys.stdin)
    else:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("input JSON must be an object")
    return value


def _spline_from_config(config: dict[str, Any]) -> Spline:
    points = config.get("points")
    if not isinstance(points, list):
        raise ValueError("config.points must be an array of [x, y] pairs")
    boundary = config.get("boundary", "natural")
    left_derivative: float | None = None
    right_derivative: float | None = None
    if isinstance(boundary, dict):
        mode = boundary.get("mode", "natural")
        left_derivative = boundary.get("left_derivative")
        right_derivative = boundary.get("right_derivative")
    else:
        mode = boundary
    return Spline(
        points,
        boundary=mode,
        left_derivative=left_derivative,
        right_derivative=right_derivative,
    )


def _summary(spline: Spline) -> dict[str, Any]:
    return {
        "version": version(),
        "identity": list(spline.identity),
        "boundary": spline.boundary_mode.name.lower(),
        "domain": list(spline.domain),
        "control_count": spline.control_count,
        "knot_count": spline.knot_count,
        "segment_count": spline.segment_count,
        "interval_count": spline.interval_count,
        "empty_interval_count": spline.empty_interval_count,
        "duplicate_group_count": spline.duplicate_group_count,
        "storage_bytes": spline.storage_bytes,
        "empty_intervals": spline.empty_intervals(),
    }


def _emit(value: object, output: str | None) -> None:
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=True) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _command_eval(args: argparse.Namespace) -> int:
    config = _read_json(args.input)
    with _spline_from_config(config) as spline:
        queries = config.get("queries")
        if queries is None:
            queries = []
        if not isinstance(queries, list):
            raise ValueError("config.queries must be an array")
        queries = [*queries, *args.query]
        if not queries:
            raise ValueError("provide queries in JSON or with --query")
        results = spline.evaluate_many(float(value) for value in queries)
        payload = _summary(spline)
        payload["results"] = [result.as_dict() for result in results]
        _emit(payload, args.output)
    return 0


def _command_info(args: argparse.Namespace) -> int:
    config = _read_json(args.input)
    with _spline_from_config(config) as spline:
        payload = _summary(spline)
        payload["intervals"] = [
            interval.as_dict() for interval in spline.intervals()
        ]
        _emit(payload, args.output)
    return 0


def _command_bench(args: argparse.Namespace) -> int:
    subprocess.run(["make", str(NATIVE_BENCH.relative_to(ROOT))],
                   cwd=ROOT, check=True)
    command = [
        str(NATIVE_BENCH),
        "--n",
        str(args.n),
        "--queries",
        str(args.queries),
    ]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cubic_spline",
        description="Cubic spline JSON CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = subparsers.add_parser("eval", help="evaluate JSON queries")
    evaluate_parser.add_argument("input", help="JSON file, or - for stdin")
    evaluate_parser.add_argument("--query", action="append", type=float,
                                 default=[], help="additional query value")
    evaluate_parser.add_argument("--output")
    evaluate_parser.set_defaults(handler=_command_eval)

    info_parser = subparsers.add_parser("info", help="show intervals and identity")
    info_parser.add_argument("input", help="JSON file, or - for stdin")
    info_parser.add_argument("--output")
    info_parser.set_defaults(handler=_command_info)

    bench_parser = subparsers.add_parser("bench", help="run native throughput test")
    bench_parser.add_argument("--n", type=int, default=4096)
    bench_parser.add_argument("--queries", type=int, default=16000000)
    bench_parser.set_defaults(handler=_command_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, SplineError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
