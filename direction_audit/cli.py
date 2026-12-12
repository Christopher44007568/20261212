"""Command-line interface for direction audits."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO

from .core import DirectionAuditError, audit_directions


ANGLE_FIELD_NAMES = {
    "angle",
    "angles",
    "direction",
    "directions",
    "bearing",
    "heading",
    "degrees",
    "degree",
    "value",
    "theta",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m direction_audit",
        description="Audit circular directions, cross-zero sectors and uniformity.",
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        metavar="INPUT",
        help="JSON array, JSONL, CSV file, or - for stdin. Defaults to stdin.",
    )
    parser.add_argument(
        "--input",
        dest="input_option",
        help="Input file path. Accepted as an alternative to the positional argument.",
    )
    parser.add_argument(
        "--unit",
        choices=("degree", "radian"),
        default="degree",
        help="Unit of the input angles. Defaults to degree.",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "json", "jsonl", "csv"),
        default="auto",
        help="Input format. Auto-detected from the file name and content.",
    )
    parser.add_argument("--output", help="Write the JSON report to this file.")
    parser.add_argument("--pretty", action="store_true", help="Indent JSON output.")
    return parser


def _read_text(source: str | None) -> str:
    if source is None or source == "-":
        return sys.stdin.read()
    path = Path(source)
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"cannot read input file {source!r}: {exc}") from exc


def _detect_format(text: str, source: str | None, requested: str) -> str:
    if requested != "auto":
        return requested
    if source and source != "-":
        suffix = Path(source).suffix.lower()
        if suffix == ".json":
            return "json"
        if suffix in (".jsonl", ".ndjson"):
            return "jsonl"
        if suffix in (".csv", ".tsv"):
            return "csv"
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        return "json"
    if "," in text or "\t" in text:
        return "csv"
    return "jsonl"


def _angle_from_record(record: Any) -> Any:
    if isinstance(record, (int, float, str)) and not isinstance(record, bool):
        return record
    if isinstance(record, bool):
        return float(record)
    if isinstance(record, dict):
        for key, value in record.items():
            if str(key).lower() in ANGLE_FIELD_NAMES:
                if isinstance(value, list):
                    return value
                return value
    raise ValueError("record does not contain an angle field")


def _extract_angles(records: Iterable[Any]) -> list[Any]:
    angles: list[Any] = []
    for record in records:
        angle = _angle_from_record(record)
        if isinstance(angle, list):
            angles.extend(angle)
        else:
            angles.append(angle)
    return angles


def _parse_json(text: str) -> list[Any]:
    value = json.loads(text)
    if isinstance(value, list):
        if any(isinstance(record, dict) for record in value):
            return _extract_angles(value)
        return value
    if isinstance(value, dict) and isinstance(value.get("angles"), list):
        angles = value["angles"]
        if any(isinstance(record, dict) for record in angles):
            return _extract_angles(angles)
        return angles
    if isinstance(value, dict) and isinstance(value.get("directions"), list):
        directions = value["directions"]
        if any(isinstance(record, dict) for record in directions):
            return _extract_angles(directions)
        return directions
    raise ValueError("JSON input must be an angle array or an object with angles")


def _parse_jsonl(text: str) -> list[Any]:
    angles: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL on line {line_number}: {exc.msg}") from exc
        angles.extend(_extract_angles([record]))
    return angles


def _parse_csv(text: str) -> list[Any]:
    lines = text.splitlines()
    first_line = lines[0] if lines else ""
    delimiter = "\t" if "\t" in first_line else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []

    header = [cell.strip().lower() for cell in rows[0]]
    angle_column = next(
        (index for index, name in enumerate(header) if name in ANGLE_FIELD_NAMES),
        None,
    )
    if angle_column is not None:
        return [row[angle_column] for row in rows[1:] if angle_column < len(row)]

    def is_number(cell: str) -> bool:
        try:
            float(cell.strip())
            return True
        except ValueError:
            return False

    if all(is_number(cell) for cell in rows[0]):
        return [cell for row in rows for cell in row if cell.strip()]

    return [row[0] for row in rows if row]


def parse_angles(text: str, source: str | None = None, fmt: str = "auto") -> list[Any]:
    detected = _detect_format(text, source, fmt)
    if detected == "json":
        return _parse_json(text)
    if detected == "jsonl":
        return _parse_jsonl(text)
    if detected == "csv":
        return _parse_csv(text)
    raise DirectionAuditError(f"unsupported input format: {fmt}")


def render_report(report: Mapping[str, Any], pretty: bool = False) -> str:
    return json.dumps(
        report,
        ensure_ascii=False,
        indent=2 if pretty else None,
        sort_keys=False,
        allow_nan=False,
    )


def main(argv: list[str] | None = None, stdin: TextIO | None = None) -> int:
    args = _parser().parse_args(argv)
    if stdin is not None:
        original_stdin = sys.stdin
        sys.stdin = stdin
    try:
        try:
            input_source = args.input_option or args.input_path
            text = _read_text(input_source)
            angles = parse_angles(text, input_source, args.format)
            report = audit_directions(angles, unit=args.unit)
            rendered = render_report(report, pretty=args.pretty)
        except (OSError, ValueError, DirectionAuditError, json.JSONDecodeError) as exc:
            error = {
                "schema_version": "direction-audit/1.0",
                "status": "input_error",
                "error": str(exc),
            }
            print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
            return 2

        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    finally:
        if stdin is not None:
            sys.stdin = original_stdin


if __name__ == "__main__":
    raise SystemExit(main())
