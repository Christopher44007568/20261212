"""Command-line interface for scale internal-consistency audits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .core import AuditReport, audit_payload, audit_scale, audit_shards
from .errors import ScaleAuditError

METADATA_COLUMNS = {
    "questionnaire_id",
    "questionnaireId",
    "respondent_id",
    "respondentId",
    "submission_id",
    "submissionId",
    "response_id",
    "responseId",
    "case_id",
    "caseId",
    "qid",
    "id",
    "item_versions",
    "itemVersions",
    "versions",
    "shard_id",
    "shardId",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scale-audit",
        description="Audit reversed-item identity, covariance, total variance, N, and Cronbach alpha.",
    )
    parser.add_argument("input", nargs="?", help="JSON/JSONL/CSV input path; defaults to stdin")
    parser.add_argument(
        "--format",
        choices=("auto", "json", "jsonl", "csv"),
        default="auto",
        help="Input format. Auto uses the file extension or JSON for stdin.",
    )
    parser.add_argument("--items", help="Optional JSON file containing the item catalog")
    parser.add_argument(
        "--reverse-item",
        action="append",
        default=[],
        metavar="ITEM_ID",
        help="Mark an item as reverse-scored. May be repeated.",
    )
    parser.add_argument("--scale-min", type=float, default=None)
    parser.add_argument("--scale-max", type=float, default=None)
    parser.add_argument("--output", "-o", help="Write JSON report to this path instead of stdout")
    parser.add_argument("--indent", type=int, default=2)
    return parser


def _read_text(path: str | None) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8")
    return sys.stdin.read()


def _load_items(path: str | None) -> Any:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_jsonl(text: str) -> list[Any]:
    rows: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ScaleAuditError(f"invalid JSONL on line {line_number}: {exc.msg}") from exc
    return rows


def _read_csv(text: str, item_catalog: Any) -> tuple[list[dict[str, Any]], list[str]]:
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise ScaleAuditError("CSV input has no header row")
    headers = [name.strip() for name in reader.fieldnames]
    if item_catalog is not None:
        catalog_data = item_catalog
        if isinstance(catalog_data, dict) and "items" in catalog_data:
            catalog_data = catalog_data["items"]
        if isinstance(catalog_data, list):
            item_columns = []
            for spec in catalog_data:
                if isinstance(spec, str):
                    item_columns.append(spec)
                elif isinstance(spec, dict):
                    item_id = spec.get("item_id") or spec.get("itemId") or spec.get("id")
                    if item_id:
                        item_columns.append(str(item_id))
            missing = [name for name in item_columns if name not in headers]
            if missing:
                raise ScaleAuditError(f"CSV missing item columns: {', '.join(missing)}")
        else:
            raise ScaleAuditError("--items CSV catalog must be a list or an object with items")
    else:
        item_columns = [name for name in headers if name not in METADATA_COLUMNS]

    records: list[dict[str, Any]] = []
    for row_number, row in enumerate(reader, start=2):
        record: dict[str, Any] = {}
        identity = next(
            (row.get(key) for key in ("questionnaire_id", "id", "respondent_id", "submission_id", "qid") if row.get(key)),
            None,
        )
        if identity is not None:
            record["questionnaire_id"] = identity
        scores = {column: row.get(column, "") for column in item_columns}
        record["responses"] = scores
        if row.get("item_versions"):
            try:
                record["item_versions"] = json.loads(row["item_versions"])
            except json.JSONDecodeError as exc:
                raise ScaleAuditError(f"row {row_number} has invalid item_versions JSON") from exc
        records.append(record)
    return records, item_columns


def _detect_format(path: str | None, requested: str, text: str) -> str:
    if requested != "auto":
        return requested
    if path:
        suffix = Path(path).suffix.lower()
        if suffix == ".jsonl":
            return "jsonl"
        if suffix == ".csv":
            return "csv"
        if suffix == ".json":
            return "json"
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        return "json"
    if "," in text.splitlines()[0] if text.splitlines() else False:
        return "csv"
    return "jsonl"


def run(argv: Sequence[str] | None = None) -> AuditReport:
    args = build_parser().parse_args(argv)
    text = _read_text(args.input)
    item_catalog = _load_items(args.items)
    input_format = _detect_format(args.input, args.format, text)

    options: dict[str, Any] = {
        "reverse_item_ids": args.reverse_item or None,
        "scale_min": args.scale_min,
        "scale_max": args.scale_max,
    }

    if input_format == "json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScaleAuditError(f"invalid JSON: {exc.msg} at line {exc.lineno}") from exc
        if isinstance(payload, list):
            return audit_scale(payload, items=item_catalog, **options)
        if item_catalog is not None:
            payload = {**payload, "items": item_catalog}
        if args.reverse_item:
            payload.setdefault("reverse_items", args.reverse_item)
        if args.scale_min is not None:
            payload.setdefault("scale_min", args.scale_min)
        if args.scale_max is not None:
            payload.setdefault("scale_max", args.scale_max)
        return audit_payload(payload)

    if input_format == "jsonl":
        shards = _read_jsonl(text)
        return audit_shards(shards, items=item_catalog, **options)

    records, csv_item_columns = _read_csv(text, item_catalog)
    csv_items = item_catalog if item_catalog is not None else csv_item_columns
    return audit_shards(records, items=csv_items, **options)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(argv)
        rendered = report.to_json(indent=args.indent)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0
    except (ScaleAuditError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
