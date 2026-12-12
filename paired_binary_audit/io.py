"""Input loading for JSONL, JSON envelopes, CSV, and TSV shards."""

from __future__ import annotations

import csv
import io as _io
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .core import (
    SIDE_A,
    SIDE_B,
    _WideRecord,
    extract_long_event,
    normalize_binary_value,
)

ENVELOPE_KEYS = (
    "records",
    "shards",
    "data",
    "rows",
    "items",
    "observations",
    "samples",
    "events",
    "results",
)


def read_text(source: str | Path | None) -> str:
    if source is None or source == "-":
        return sys.stdin.read()
    return Path(source).read_text(encoding="utf-8-sig")


def parse_json_records(text: str) -> list[Any]:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        records: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
        return records

    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ENVELOPE_KEYS:
            if key in value and isinstance(value[key], list):
                return list(value[key])
        # A single record object.
        return [value]
    raise ValueError(f"unsupported JSON root type: {type(value).__name__}")


def parse_delimited_records(text: str, delimiter: str = ",") -> list[dict[str, str]]:
    reader = csv.DictReader(_io.StringIO(text), delimiter=delimiter)
    if reader.fieldnames is None:
        return []
    return [dict(row) for row in reader]


def parse_records_text(text: str, source_name: str = "<stdin>", format_name: str = "auto") -> list[Any]:
    fmt = format_name.lower()
    name = source_name.lower()
    if fmt == "csv" or (fmt == "auto" and name.endswith(".csv")):
        return parse_delimited_records(text, ",")
    if fmt == "tsv" or (fmt == "auto" and name.endswith(".tsv")):
        return parse_delimited_records(text, "\t")
    if fmt in ("json", "jsonl", "ndjson"):
        return parse_json_records(text)

    # Auto detection: delimited headers are recognizable even without an
    # extension; otherwise try JSON/JSONL.
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if "," in first_line and not first_line.startswith("{"):
        return parse_delimited_records(text, ",")
    if "\t" in first_line and not first_line.startswith("{"):
        return parse_delimited_records(text, "\t")
    return parse_json_records(text)


def load_shard(path: str | Path | None, format_name: str = "auto") -> list[Any]:
    source_name = "-" if path is None or path == "-" else str(path)
    return parse_records_text(read_text(path), source_name, format_name)


def load_shards(paths: Sequence[str | Path], format_name: str = "auto") -> list[list[Any]]:
    if not paths:
        return [load_shard(None, format_name)]
    return [load_shard(path, format_name) for path in paths]


def canonical_events(record: Any) -> list[tuple[Any, int, int | None]]:
    """Expand one input record into canonical long events."""
    try:
        return [extract_long_event(record)]
    except _WideRecord as wide:
        return [
            (wide.identity, SIDE_A, normalize_binary_value(wide.a_value)),
            (wide.identity, SIDE_B, normalize_binary_value(wide.b_value)),
        ]


def iter_canonical_events(records: Iterable[Any]) -> Iterator[tuple[Any, int, int | None]]:
    for record in records:
        yield from canonical_events(record)


def analyze_loaded_records(
    records: Iterable[Any],
    confidence: float = 0.95,
    backend: str = "auto",
) -> dict[str, Any]:
    """Analyze parsed records, optionally using the native tally kernel."""
    if backend == "python":
        from .core import analyze_records as _analyze_records

        return _analyze_records(records, confidence=confidence)

    from .core import analyze_long_events

    return analyze_long_events(
        iter_canonical_events(records),
        confidence=confidence,
        backend=backend,
    )


def write_json_report(report: Mapping[str, Any], output: str | Path | None = None, pretty: bool = False) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
    if output is None or output == "-":
        sys.stdout.write(text + "\n")
        return
    Path(output).write_text(text + "\n", encoding="utf-8")
