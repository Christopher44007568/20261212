"""Command-line interface for cross-correlation lag scans."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .errors import CrossLagAuditError
from .scanner import ScanConfig, scan_lags


TIME_COLUMNS = (
    "time",
    "timestamp",
    "ts",
    "t",
    "time_seconds",
    "timestamp_seconds",
    "time_ms",
    "timestamp_ms",
    "timestamp_millis",
    "datetime",
    "时间",
    "时间戳",
    "采样时间",
)
VALUE_COLUMNS = (
    "value",
    "values",
    "y",
    "x",
    "metric",
    "metrics",
    "count",
    "amount",
    "v",
    "值",
    "数值",
    "指标值",
)


def _detect_column(fieldnames: list[str] | None, aliases: tuple[str, ...]) -> str | None:
    if not fieldnames:
        return None
    lowered = {name.strip().lower(): name for name in fieldnames}
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def read_csv_stream(path: Path) -> dict[str, Any]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        time_column = _detect_column(reader.fieldnames, TIME_COLUMNS)
        value_column = _detect_column(reader.fieldnames, VALUE_COLUMNS)
        if value_column is None:
            raise CrossLagAuditError(f"CSV {path} has no recognized value column")
        values: list[Any] = []
        times: list[Any] = []
        has_time = time_column is not None
        for row in reader:
            values.append(row[value_column])
            if has_time:
                times.append(row[time_column])
    result: dict[str, Any] = {"values": values}
    if has_time:
        result["times"] = times
    return result


def read_jsonl_stream(path: Path) -> list[Any]:
    records: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise CrossLagAuditError(f"invalid JSONL at {path}:{line_number}") from exc
    return records


def read_stream_file(path_text: str) -> Any:
    path = Path(path_text)
    if not path.is_file():
        raise CrossLagAuditError(f"input file does not exist: {path_text}")
    suffix = path.suffix.lower()
    if suffix == ".csv" or suffix == ".tsv":
        return read_csv_stream(path)
    if suffix == ".jsonl" or suffix == ".ndjson":
        return read_jsonl_stream(path)
    if suffix == ".json":
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CrossLagAuditError(f"invalid JSON file {path}: {exc}") from exc
    raise CrossLagAuditError(f"unsupported input format: {suffix or 'no extension'}")


def _write_report(report: dict[str, Any], output: str | None, pretty: bool) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cross-lag-audit", description="Cross-correlation lag scan audit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="Scan lag correlations")
    scan.add_argument("--job", help="JSON job file containing left/right streams and options")
    scan.add_argument("--left", help="Left stream file (JSON, JSONL, CSV)")
    scan.add_argument("--right", help="Right stream file (JSON, JSONL, CSV)")
    scan.add_argument("--output", "-o", help="Write JSON report to this path")
    scan.add_argument("--pretty", action="store_true", help="Pretty-print stdout JSON")
    scan.add_argument("--max-lag", type=int, default=None)
    scan.add_argument("--lag-min", type=int, default=None)
    scan.add_argument("--lag-max", type=int, default=None)
    scan.add_argument("--max-lag-seconds", default=None)
    scan.add_argument("--alignment", choices=["auto", "index", "time", "timestamp"], default=None)
    scan.add_argument("--time-unit", default=None)
    scan.add_argument("--tick-seconds", default=None)
    scan.add_argument(
        "--duplicate-policy",
        choices=["ordered_occurrence", "cartesian"],
        default=None,
    )
    scan.add_argument("--alpha", type=float, default=None)
    scan.add_argument("--backend", choices=["auto", "native", "python"], default=None)

    bench = subparsers.add_parser("benchmark", help="Run the performance contract benchmark")
    bench.add_argument("--pairs", type=int, default=4_000_000)
    bench.add_argument("--rounds", type=int, default=5)
    bench.add_argument("--output", "-o", default="artifacts/benchmark-report.json")
    return parser


def _scan_from_args(args: argparse.Namespace) -> dict[str, Any]:
    job: dict[str, Any] = {}
    if args.job:
        job_path = Path(args.job)
        try:
            loaded = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CrossLagAuditError(f"cannot read job {args.job}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise CrossLagAuditError("job file must contain a JSON object")
        job = loaded

    if args.left and args.right:
        left: Any = read_stream_file(args.left)
        right: Any = read_stream_file(args.right)
    elif "left" in job and "right" in job:
        left = job.pop("left")
        right = job.pop("right")
    elif not sys.stdin.isatty():
        try:
            stdin_payload = json.load(sys.stdin)
        except json.JSONDecodeError as exc:
            raise CrossLagAuditError(f"stdin is not valid JSON: {exc}") from exc
        if not isinstance(stdin_payload, dict) or "left" not in stdin_payload or "right" not in stdin_payload:
            raise CrossLagAuditError("stdin JSON must contain left and right")
        left = stdin_payload.pop("left")
        right = stdin_payload.pop("right")
        job.update(stdin_payload)
    else:
        raise CrossLagAuditError("provide --job, --left/--right, or a JSON payload on stdin")

    config_fields = set(ScanConfig.__dataclass_fields__)
    options: dict[str, Any] = {key: value for key, value in job.items() if key in config_fields}
    cli_options = {
        "max_lag": args.max_lag,
        "lag_min": args.lag_min,
        "lag_max": args.lag_max,
        "max_lag_seconds": args.max_lag_seconds,
        "alignment": args.alignment,
        "time_unit": args.time_unit,
        "tick_seconds": args.tick_seconds,
        "duplicate_policy": args.duplicate_policy,
        "confidence_alpha": args.alpha,
        "backend": args.backend,
    }
    options.update({key: value for key, value in cli_options.items() if value is not None})
    report = scan_lags(left, right, **options)
    return report.to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            report = _scan_from_args(args)
            _write_report(report, args.output, args.pretty)
            return 0
        if args.command == "benchmark":
            from .benchmark import run_benchmark

            report = run_benchmark(planned_pairs=args.pairs, rounds=args.rounds)
            _write_report(report, args.output, True)
            return 0 if report.get("passed") else 1
        parser.error(f"unknown command {args.command}")
        return 2
    except CrossLagAuditError as exc:
        print(json.dumps({"error": "input_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"error": "runtime_error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
