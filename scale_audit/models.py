"""Serializable audit result model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "scale-internal-consistency-audit/1"

STATUS_EMPTY_ITEMS = "empty_items"
STATUS_NO_VALID_QUESTIONNAIRES = "no_valid_questionnaires"
STATUS_SINGLE_ITEM = "single_item"
STATUS_INSUFFICIENT_QUESTIONNAIRES = "insufficient_valid_questionnaires"
STATUS_ZERO_TOTAL_VARIANCE = "zero_total_variance"
STATUS_OK = "ok"


@dataclass(slots=True)
class AuditReport:
    schema_version: str
    status: str
    coefficient_name: str | None
    coefficient: float | None
    coefficient_convention: str
    item_order: list[str]
    reverse_item_ids: list[str]
    reverse_items: list[dict[str, Any]]
    item_versions: dict[str, str]
    constant_item_ids: list[str]
    item_variances: list[float | None]
    item_covariance: list[list[float | None]]
    covariance_ddof: int | None
    population_item_covariance: list[list[float | None]]
    population_covariance_ddof: int
    total_variance: float | None
    total_variance_ddof: int | None
    population_total_variance: float | None
    valid_questionnaire_count: int
    unique_questionnaire_count: int
    raw_questionnaire_records: int
    duplicate_questionnaire_records: int
    duplicate_questionnaire_ids: list[str]
    excluded_questionnaire_count: int
    exclusion_reasons: dict[str, int]
    missing_score_count: int
    reverse_transform_count: int
    reverse_identity_check_count: int
    item_version_check_count: int
    catalog_reconciliation_count: int
    pair_accumulator_count: int
    pair_state_complexity: str
    shard_status: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    identity_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2, ensure_ascii: bool = False) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=ensure_ascii, allow_nan=False)


def report_identity_signature(report: AuditReport | dict[str, Any]) -> tuple[Any, ...]:
    """Return the identity-sensitive parts that must not silently change."""

    data = report.to_dict() if isinstance(report, AuditReport) else report
    return (
        data["schema_version"],
        data["item_order"],
        data["reverse_item_ids"],
        data["reverse_items"],
        data["item_versions"],
        data["identity_fingerprint"],
    )
