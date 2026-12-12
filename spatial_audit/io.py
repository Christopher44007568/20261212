"""JSON and JSONL input loading for the command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import ContractError


def load_json_object(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"cannot read input {source}: {exc}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"input {source} must contain a JSON object")
    return value


def load_jsonl_objects(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    objects: list[dict[str, Any]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError(f"cannot read input {source}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(
                f"invalid JSON on line {line_number} of {source}: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise ContractError(f"line {line_number} of {source} is not a JSON object")
        objects.append(value)
    return objects


def load_input(path: str | Path) -> dict[str, Any] | list[dict[str, Any]]:
    source = Path(path)
    if source.is_dir():
        shards: list[dict[str, Any]] = []
        for child in sorted(source.iterdir()):
            if child.is_file() and child.suffix.lower() in {".json", ".jsonl"}:
                if child.suffix.lower() == ".jsonl":
                    shards.extend(load_jsonl_objects(child))
                else:
                    shards.append(load_json_object(child))
        return shards
    if source.suffix.lower() == ".jsonl":
        return load_jsonl_objects(source)
    return load_json_object(source)


def audit_input(path: str | Path, **options: Any) -> dict[str, Any]:
    from .audit import audit_payload, audit_shards

    loaded = load_input(path)
    if isinstance(loaded, list):
        return audit_shards(loaded, **options)
    return audit_payload(loaded, **options)


def write_json_report(report: dict[str, Any], output_path: str | Path | None) -> str:
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if output_path is None:
        return text
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return str(destination)
