"""Flexible normalization for questionnaire and shard payloads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable, Mapping
from typing import Any

from .catalog import ItemIdentity, normalize_item_specs
from .errors import InvalidScoreError, ScaleAuditError

QUESTIONNAIRE_ID_KEYS = (
    "questionnaire_id",
    "questionnaireId",
    "submission_id",
    "submissionId",
    "response_id",
    "responseId",
    "case_id",
    "caseId",
    "qid",
    "id",
)

SCORE_CONTAINER_KEYS = (
    "responses",
    "scores",
    "ratings",
    "answers",
    "item_scores",
    "itemScores",
    "values",
)

RECORD_LIST_KEYS = (
    "questionnaires",
    "records",
    "responses",
    "rows",
    "data",
    "items",
)

SHARD_ENVELOPE_KEYS = ("questionnaires", "records", "rows", "data")

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "missing", "undefined", "."}


@dataclass(frozen=True, slots=True)
class CanonicalQuestionnaire:
    source_index: int
    questionnaire_id: str | None
    raw_scores: list[int | float | None]
    item_versions: dict[str, str]


def parse_rating(value: Any, *, position: str = "rating") -> int | float | None:
    """Parse one rating while preserving explicit missing values."""

    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise InvalidScoreError(f"{position} must be finite")
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in MISSING_TOKENS:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise InvalidScoreError(f"{position} is not numeric: {value!r}") from exc
        if math.isnan(number):
            return None
        if not math.isfinite(number):
            raise InvalidScoreError(f"{position} must be finite")
        return int(number) if number.is_integer() else number
    raise InvalidScoreError(f"{position} has unsupported type {type(value).__name__}")


def _questionnaire_id(record: Mapping[str, Any]) -> str | None:
    for key in QUESTIONNAIRE_ID_KEYS:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _version_map(record: Mapping[str, Any]) -> dict[str, str]:
    raw_versions = record.get("item_versions")
    if raw_versions is None:
        raw_versions = record.get("itemVersions") or record.get("versions")
    if not isinstance(raw_versions, Mapping):
        return {}
    return {str(key): str(value) for key, value in raw_versions.items() if value is not None}


def _score_container(record: Mapping[str, Any]) -> Any:
    for key in SCORE_CONTAINER_KEYS:
        if key in record and record[key] is not None:
            return record[key]
    return None


def extract_questionnaire(
    record: Any,
    catalog: tuple[ItemIdentity, ...],
    source_index: int,
) -> CanonicalQuestionnaire:
    """Convert one questionnaire into catalog-ordered raw ratings."""

    k = len(catalog)

    if isinstance(record, (list, tuple)):
        values = list(record)
        questionnaire_id: str | None = None
        if k and len(values) == k + 1 and isinstance(values[0], str):
            questionnaire_id = values[0]
            values = values[1:]
        if len(values) != k:
            raise ScaleAuditError(
                f"questionnaire {source_index} has {len(values)} ratings for {k} items"
            )
        scores = [
            parse_rating(value, position=f"questionnaire {source_index} item {catalog[i].item_id}")
            for i, value in enumerate(values)
        ]
        return CanonicalQuestionnaire(source_index, questionnaire_id, scores, {})

    if not isinstance(record, Mapping):
        raise ScaleAuditError(f"questionnaire {source_index} must be an object or array")

    questionnaire_id = _questionnaire_id(record)
    versions = _version_map(record)
    container = _score_container(record)
    scores: list[int | float | None] = []

    if container is not None:
        if isinstance(container, Mapping):
            for spec in catalog:
                if spec.item_id in container:
                    raw = container[spec.item_id]
                else:
                    raw = None
                scores.append(
                    parse_rating(
                        raw,
                        position=f"questionnaire {questionnaire_id or source_index} item {spec.item_id}",
                    )
                )
        elif isinstance(container, (list, tuple)):
            values = list(container)
            if len(values) != k:
                raise ScaleAuditError(
                    f"questionnaire {questionnaire_id or source_index} has {len(values)} "
                    f"container ratings for {k} items"
                )
            scores = [
                parse_rating(
                    value,
                    position=f"questionnaire {questionnaire_id or source_index} item {catalog[i].item_id}",
                )
                for i, value in enumerate(values)
            ]
        else:
            raise ScaleAuditError("score container must be an object or array")
    else:
        for spec in catalog:
            raw = record.get(spec.item_id)
            scores.append(
                parse_rating(
                    raw,
                    position=f"questionnaire {questionnaire_id or source_index} item {spec.item_id}",
                )
            )

    return CanonicalQuestionnaire(source_index, questionnaire_id, scores, versions)


def is_shard_envelope(payload: Any) -> bool:
    return isinstance(payload, Mapping) and any(
        key in payload and isinstance(payload[key], (list, tuple)) for key in RECORD_LIST_KEYS
    )


def extract_shard_records(shard: Any) -> list[Any]:
    """Return questionnaire records contained in one shard payload."""

    if isinstance(shard, (list, tuple)):
        return list(shard)
    if isinstance(shard, Mapping):
        for key in SHARD_ENVELOPE_KEYS:
            value = shard.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        return [dict(shard)]
    if isinstance(shard, Iterable):
        return list(shard)
    raise ScaleAuditError("shard must be a list, mapping, or iterable of questionnaires")


def catalog_from_payload(
    payload: Mapping[str, Any],
    *,
    fallback_items: Any = None,
    fallback_reverse_ids: Any = None,
    fallback_scale_min: Any = None,
    fallback_scale_max: Any = None,
) -> tuple[ItemIdentity, ...]:
    if "items" in payload or "item_order" in payload or "item_ids" in payload:
        items = payload.get("items")
        if items is None:
            items = payload.get("item_order") or payload.get("item_ids")
        return normalize_item_specs(
            items,
            reverse_item_ids=payload.get("reverse_items")
            or payload.get("reverse_item_ids")
            or fallback_reverse_ids,
            scale_min=payload.get("scale_min", fallback_scale_min),
            scale_max=payload.get("scale_max", fallback_scale_max),
        )
    return normalize_item_specs(
        fallback_items,
        reverse_item_ids=fallback_reverse_ids,
        scale_min=fallback_scale_min,
        scale_max=fallback_scale_max,
    )


def questionnaires_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("questionnaires", "records", "rows", "data"):
            value = payload.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        if "responses" in payload and isinstance(payload["responses"], (Mapping, list, tuple)):
            # A top-level scale payload may use {"responses": [ ... ]}; a single
            # questionnaire's response mapping is handled by extraction.
            if isinstance(payload["responses"], (list, tuple)):
                return list(payload["responses"])
        return [dict(payload)]
    if isinstance(payload, Iterable):
        return list(payload)
    raise ScaleAuditError("audit payload must be a mapping or iterable")
