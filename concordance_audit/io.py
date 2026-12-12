"""CSV, JSON and JSONL input/output helpers with survival-field aliases."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .errors import InputFormatError
from .model import Record


IDENTITY_KEYS = (
    "identity",
    "id",
    "sample_id",
    "sampleid",
    "record_id",
    "subject_id",
    "patient_id",
    "user_id",
    "uid",
    "name",
    "sample",
    "身份",
    "样本id",
    "样本编号",
    "用户id",
    "用户编号",
    "受试者id",
)

TIME_KEYS = (
    "time",
    "event_time",
    "survival_time",
    "duration",
    "follow_up_time",
    "followup_time",
    "observed_time",
    "end_time",
    "stop_time",
    "t",
    "时间",
    "结局时间",
    "观察时间",
    "随访时间",
    "生存时间",
)

EVENT_KEYS = (
    "event",
    "events",
    "event_indicator",
    "event_status",
    "is_event",
    "observed",
    "status",
    "y",
    "label",
    "censored",
    "censor",
    "censoring",
    "事件",
    "是否事件",
    "事件状态",
    "结局",
    "结局状态",
    "是否删失",
    "删失",
    "状态",
)

SCORE_KEYS = (
    "score",
    "risk_score",
    "risk",
    "prediction",
    "predictions",
    "predicted",
    "predicted_score",
    "estimate",
    "hat",
    "y_pred",
    "rank_score",
    "model_score",
    "评分",
    "风险评分",
    "风险",
    "预测分",
    "预测评分",
    "模型评分",
)

TRUE_TOKENS = {
    "1", "true", "t", "yes", "y", "event", "events", "uncensored",
    "dead", "death", "failed", "failure", "occurred", "发生", "事件", "是", "真",
}
FALSE_TOKENS = {
    "0", "false", "f", "no", "n", "censored", "censor", "censoring",
    "alive", "survived", "right_censored", "删失", "未发生", "否", "假",
}


def _normalized_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_").replace("-", "_")


def _first_value(obj: dict[str, Any], aliases: Sequence[str]) -> Any:
    normalized = {_normalized_key(key): value for key, value in obj.items()}
    for alias in aliases:
        key = _normalized_key(alias)
        if key in normalized and normalized[key] is not None:
            return normalized[key]
    return None


def parse_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise InputFormatError(f"{field_name} must be numeric, got boolean {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        try:
            number = float(text)
        except ValueError as exc:
            raise InputFormatError(f"{field_name} is not numeric: {value!r}") from exc
    else:
        raise InputFormatError(f"{field_name} has unsupported type {type(value).__name__}")
    if number != number or number in (float("inf"), float("-inf")):
        raise InputFormatError(f"{field_name} must be finite, got {value!r}")
    return number


def parse_event(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) == 1.0:
            return True
        if float(value) == 0.0:
            return False
        raise InputFormatError(f"event indicator must be 0 or 1, got {value!r}")
    if isinstance(value, str):
        token = value.strip().lower()
        if token in TRUE_TOKENS:
            return True
        if token in FALSE_TOKENS:
            return False
        try:
            return parse_event(float(token))
        except InputFormatError:
            pass
    raise InputFormatError(f"cannot interpret event/censoring value: {value!r}")


def records_from_objects(
    objects: Iterable[dict[str, Any]],
    *,
    source: str | None = None,
) -> list[Record]:
    records: list[Record] = []
    for row_index, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise InputFormatError(f"record {row_index + 1} must be an object")

        raw_identity = _first_value(obj, IDENTITY_KEYS)
        time_value = _first_value(obj, TIME_KEYS)
        event_value = _first_value(obj, EVENT_KEYS)
        score_value = _first_value(obj, SCORE_KEYS)

        if time_value is None:
            raise InputFormatError(
                f"{source or 'input'} row {row_index + 1} is missing a time field"
            )
        if event_value is None:
            raise InputFormatError(
                f"{source or 'input'} row {row_index + 1} is missing an event/status field"
            )
        if score_value is None:
            raise InputFormatError(
                f"{source or 'input'} row {row_index + 1} is missing a score field"
            )

        identity = raw_identity
        if identity is None or (isinstance(identity, str) and not identity.strip()):
            identity = f"__row_{source or 'input'}_{row_index + 1}"

        records.append(
            Record(
                identity=identity,
                time=parse_number(time_value, "time"),
                event=parse_event(event_value),
                score=parse_number(score_value, "score"),
                source=source,
                row_index=row_index,
            )
        )
    return records


def _extract_json_records(payload: Any, source: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "samples", "cohort", "items", "rows", "observations"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if any(_first_value(payload, aliases) is not None for aliases in (TIME_KEYS,)):
            return [payload]
    raise InputFormatError(f"{source} JSON must be a record list or an object containing records")


def parse_text(text: str, *, source: str = "<stdin>") -> list[Record]:
    stripped = text.strip()
    if not stripped:
        return []

    first_char = stripped[0]
    if first_char in "[{":
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            objects: list[dict[str, Any]] = []
            for line_number, line in enumerate(text.splitlines(), start=1):
                line = line.strip()
                if line:
                    try:
                        objects.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise InputFormatError(
                            f"{source}:{line_number} is not valid JSON/JSONL"
                        ) from exc
            return records_from_objects(objects, source=source)
        return records_from_objects(_extract_json_records(payload, source), source=source)

    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    delimiter = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(lines, delimiter=delimiter)
    if reader.fieldnames is None:
        raise InputFormatError(f"{source} CSV has no header")
    return records_from_objects(list(reader), source=source)


def read_inputs(paths: Sequence[str | Path]) -> list[Record]:
    records: list[Record] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise InputFormatError(f"cannot read input {path}: {exc}") from exc
        records.extend(parse_text(text, source=str(path)))
    return records


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
            handle.write("\n")
            count += 1
    return count


def records_to_jsonl(rows: Iterator[dict[str, Any]] | Iterable[dict[str, Any]], path: str | Path) -> int:
    return write_jsonl(path, rows)
