"""Independent whole-batch reference using 60-digit decimal arithmetic.

This module deliberately materializes and re-derives the complete batch instead
of reusing the streaming accumulator formulas.  It is the oracle for shard,
order, duplicate, missing, and reverse-identity differential tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from typing import Any, Iterable

from .catalog import ItemIdentity, normalize_item_specs
from .errors import DuplicateQuestionnaireError, InvalidScoreError
from .input import extract_questionnaire
from .models import (
    STATUS_EMPTY_ITEMS,
    STATUS_INSUFFICIENT_QUESTIONNAIRES,
    STATUS_NO_VALID_QUESTIONNAIRES,
    STATUS_SINGLE_ITEM,
    STATUS_ZERO_TOTAL_VARIANCE,
)

getcontext().prec = 60


@dataclass(slots=True)
class ReferenceAudit:
    status: str
    coefficient: Decimal | None
    coefficient_name: str | None
    item_order: list[str]
    reverse_item_ids: list[str]
    reverse_items: list[dict[str, Any]]
    item_versions: dict[str, str]
    constant_item_ids: list[str]
    item_variances: list[Decimal | None]
    item_covariance: list[list[Decimal | None]]
    population_item_covariance: list[list[Decimal | None]]
    total_variance: Decimal | None
    population_total_variance: Decimal | None
    valid_questionnaire_count: int
    unique_questionnaire_count: int
    raw_questionnaire_records: int
    duplicate_questionnaire_records: int
    excluded_questionnaire_count: int
    missing_score_count: int
    reverse_transform_count: int
    pair_accumulator_count: int
    warnings: list[str] = field(default_factory=list)

    def float_report(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, Decimal):
                return float(value)
            if isinstance(value, list):
                return [convert(item) for item in value]
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            return value

        return convert(self.__dict__)


def _decimal(value: int | float | str) -> Decimal:
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(value)


def _scored_decimal(spec: ItemIdentity, raw: int | float) -> Decimal:
    raw_decimal = _decimal(raw)
    if not spec.reverse:
        return raw_decimal
    if spec.scale_min is None or spec.scale_max is None:
        raise InvalidScoreError(f"reverse item {spec.item_id!r} lacks bounds")
    return _decimal(spec.scale_min) + _decimal(spec.scale_max) - raw_decimal


def reference_audit(
    questionnaires: Iterable[Any],
    *,
    items: Any = None,
    reverse_item_ids: Any = None,
    scale_min: Any = None,
    scale_max: Any = None,
) -> ReferenceAudit:
    catalog = normalize_item_specs(
        items,
        reverse_item_ids=reverse_item_ids,
        scale_min=scale_min,
        scale_max=scale_max,
    )
    k = len(catalog)
    records = list(questionnaires)

    seen: dict[str, tuple[tuple[Any, ...], tuple[tuple[str, str], ...]]] = {}
    anonymous_count = 0
    duplicate_records = 0
    missing_count = 0
    excluded_count = 0
    reverse_transforms = 0
    valid_rows: list[list[Decimal]] = []
    min_values: list[Decimal | None] = [None] * k
    max_values: list[Decimal | None] = [None] * k

    for source_index, record in enumerate(records):
        canonical = extract_questionnaire(record, catalog, source_index)
        qid = canonical.questionnaire_id
        identity_payload = (
            tuple(canonical.raw_scores),
            tuple(sorted(canonical.item_versions.items())),
        )
        if qid is not None:
            previous = seen.get(qid)
            if previous is not None:
                if previous != identity_payload:
                    raise DuplicateQuestionnaireError(
                        f"questionnaire {qid!r} was repeated with different contents"
                    )
                duplicate_records += 1
                continue
            seen[qid] = identity_payload
        else:
            anonymous_count += 1

        if k == 0:
            continue

        if any(score is None for score in canonical.raw_scores):
            missing_count += sum(score is None for score in canonical.raw_scores)
            excluded_count += 1
            continue

        scored_row: list[Decimal] = []
        for index, (spec, raw) in enumerate(zip(catalog, canonical.raw_scores)):
            assert raw is not None
            if spec.scale_min is not None and raw < spec.scale_min:
                raise InvalidScoreError(
                    f"questionnaire {qid or source_index} item {spec.item_id} below minimum"
                )
            if spec.scale_max is not None and raw > spec.scale_max:
                raise InvalidScoreError(
                    f"questionnaire {qid or source_index} item {spec.item_id} above maximum"
                )
            scored = _scored_decimal(spec, raw)
            scored_row.append(scored)
            if spec.reverse:
                reverse_transforms += 1
            if min_values[index] is None or scored < min_values[index]:
                min_values[index] = scored
            if max_values[index] is None or scored > max_values[index]:
                max_values[index] = scored
        valid_rows.append(scored_row)

    n = len(valid_rows)
    reverse_specs = [spec for spec in catalog if spec.reverse]
    constant_ids = [
        spec.item_id
        for index, spec in enumerate(catalog)
        if n >= 2 and min_values[index] == max_values[index]
    ]
    warnings: list[str] = []

    sample_cov: list[list[Decimal | None]]
    population_cov: list[list[Decimal | None]]
    variances: list[Decimal | None]
    total_variance: Decimal | None = None
    population_total: Decimal | None = None
    coefficient: Decimal | None = None
    coefficient_name: str | None = "cronbach_alpha"
    status = "ok"

    if k == 0:
        status = STATUS_EMPTY_ITEMS
        coefficient_name = None
        sample_cov, population_cov, variances = [], [], []
        warnings.append("No item definitions were supplied; Cronbach alpha is undefined.")
    elif n == 0:
        status = STATUS_NO_VALID_QUESTIONNAIRES
        coefficient_name = None
        sample_cov = [[None] * k for _ in range(k)]
        population_cov = [[None] * k for _ in range(k)]
        variances = [None] * k
    elif n == 1:
        status = STATUS_INSUFFICIENT_QUESTIONNAIRES
        coefficient_name = None
        sample_cov = [[None] * k for _ in range(k)]
        population_cov = [[Decimal(0)] * k for _ in range(k)]
        variances = [None] * k
        population_total = Decimal(0)
    elif k == 1:
        status = STATUS_SINGLE_ITEM
        coefficient_name = None
        mean = sum((row[0] for row in valid_rows), Decimal(0)) / Decimal(n)
        centered_sq = sum(((row[0] - mean) ** 2 for row in valid_rows), Decimal(0))
        sample_variance = centered_sq / Decimal(n - 1)
        population_variance = centered_sq / Decimal(n)
        variances = [sample_variance]
        sample_cov = [[sample_variance]]
        population_cov = [[population_variance]]
        total_variance = sample_variance
        population_total = population_variance
        warnings.append("A single item cannot define Cronbach alpha; no coefficient was fabricated.")
    else:
        means = [sum((row[i] for row in valid_rows), Decimal(0)) / Decimal(n) for i in range(k)]
        centered = [[row[i] - means[i] for i in range(k)] for row in valid_rows]

        variances = []
        sample_cov = [[None] * k for _ in range(k)]
        population_cov = [[None] * k for _ in range(k)]
        for i in range(k):
            centered_sq = sum((value * value for value in (row[i] for row in centered)), Decimal(0))
            sample_variance = centered_sq / Decimal(n - 1)
            population_variance = centered_sq / Decimal(n)
            variances.append(sample_variance)
            sample_cov[i][i] = sample_variance
            population_cov[i][i] = population_variance

        for i in range(k):
            for j in range(i + 1, k):
                cross = sum(
                    (centered[row_index][i] * centered[row_index][j] for row_index in range(n)),
                    Decimal(0),
                )
                sample_value = cross / Decimal(n - 1)
                population_value = cross / Decimal(n)
                sample_cov[i][j] = sample_cov[j][i] = sample_value
                population_cov[i][j] = population_cov[j][i] = population_value

        # Each row of ``centered`` already contains item-centered values, so
        # its sum is the centered total score for that questionnaire.
        total_centered_sq = sum(sum(row) ** 2 for row in centered)
        total_variance = total_centered_sq / Decimal(n - 1)
        population_total = total_centered_sq / Decimal(n)

        if total_centered_sq == 0:
            status = STATUS_ZERO_TOTAL_VARIANCE
            coefficient = None
            warnings.append("Total score variance is zero; Cronbach alpha has no finite denominator.")
        else:
            coefficient = (
                Decimal(k) / Decimal(k - 1)
                * (Decimal(1) - sum(variances, Decimal(0)) / total_variance)
            )
            if constant_ids:
                warnings.append("Constant item(s) retained: " + ", ".join(constant_ids) + ".")
            if coefficient < 0:
                warnings.append("Cronbach alpha is negative; verify reverse identity and coding.")

    return ReferenceAudit(
        status=status,
        coefficient=coefficient,
        coefficient_name=coefficient_name,
        item_order=[spec.item_id for spec in catalog],
        reverse_item_ids=[spec.item_id for spec in reverse_specs],
        reverse_items=[spec.to_dict() for spec in reverse_specs],
        item_versions={spec.item_id: spec.version for spec in catalog},
        constant_item_ids=constant_ids,
        item_variances=variances,
        item_covariance=sample_cov,
        population_item_covariance=population_cov,
        total_variance=total_variance,
        population_total_variance=population_total,
        valid_questionnaire_count=n,
        unique_questionnaire_count=len(seen) + anonymous_count,
        raw_questionnaire_records=len(records),
        duplicate_questionnaire_records=duplicate_records,
        excluded_questionnaire_count=excluded_count,
        missing_score_count=missing_count,
        reverse_transform_count=reverse_transforms,
        pair_accumulator_count=k * (k - 1) // 2,
        warnings=warnings,
    )
