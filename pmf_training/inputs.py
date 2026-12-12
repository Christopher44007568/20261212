"""Input readers for PMF rating shards."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from collections.abc import Iterator, Sequence
from typing import Any

from .types import RatingRecord


USER_COLUMNS = ("user_id", "user", "uid", "userid", "u")
ITEM_COLUMNS = ("item_id", "item", "iid", "itemid", "i")
RATING_COLUMNS = ("rating", "score", "value", "r", "rate")


def _pick(row: dict[str, Any], columns: Sequence[str]) -> Any:
    lowered = {str(key).strip().lower(): value for key, value in row.items()}
    for column in columns:
        if column in lowered and lowered[column] is not None:
            return lowered[column]
    return None


def record_from_mapping(row: dict[str, Any], shard_id: str | None = None) -> RatingRecord:
    user_id = _pick(row, USER_COLUMNS)
    item_id = _pick(row, ITEM_COLUMNS)
    rating = _pick(row, RATING_COLUMNS)
    if user_id is None or item_id is None or rating is None:
        raise ValueError(f"record missing user/item/rating: {row!r}")
    return RatingRecord(
        user_id=str(user_id),
        item_id=str(item_id),
        rating=float(rating),
        record_id=row.get("record_id") or row.get("event_id"),
        version=row.get("version"),
        timestamp=row.get("timestamp") or row.get("ts"),
        shard_id=row.get("shard_id") or shard_id,
    )


def read_jsonl(path: Path) -> Iterator[RatingRecord]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if isinstance(payload, list):
                for row in payload:
                    yield record_from_mapping(row, path.stem)
            elif isinstance(payload, dict):
                if "records" in payload and isinstance(payload["records"], list):
                    for row in payload["records"]:
                        yield record_from_mapping(row, path.stem)
                else:
                    yield record_from_mapping(payload, path.stem)


def read_json(path: Path) -> Iterator[RatingRecord]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        rows = payload["records"]
    elif isinstance(payload, list):
        rows = payload
    else:
        raise ValueError(f"unsupported JSON input in {path}")
    for row in rows:
        yield record_from_mapping(row, path.stem)


def read_csv(path: Path, delimiter: str | None = None) -> Iterator[RatingRecord]:
    if delimiter is None:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            yield record_from_mapping(row, path.stem)


def read_rating_file(path: str | Path) -> Iterator[RatingRecord]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        return read_json(path)
    if suffix in {".csv", ".tsv", ".tab"}:
        return read_csv(path)
    raise ValueError(f"unsupported input format: {path.suffix}")


def expand_shard_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix.lower() in {".jsonl", ".json", ".csv", ".tsv", ".tab"}:
                    paths.append(child)
        elif any(character in str(raw) for character in "*?["):
            paths.extend(sorted(Path().glob(str(raw))))
        elif path.exists():
            paths.append(path)
        else:
            raise FileNotFoundError(f"input shard not found: {raw}")
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique
