"""Streaming internal-consistency auditor with O(k²) pair state."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .catalog import ItemIdentity, normalize_item_specs, reverse_score
from .errors import (
    AuditStateError,
    DuplicateQuestionnaireError,
    InvalidScoreError,
    ItemVersionConflictError,
)
from .input import (
    catalog_from_payload,
    extract_questionnaire,
    extract_shard_records,
    questionnaires_from_payload,
)
from .models import (
    SCHEMA_VERSION,
    STATUS_EMPTY_ITEMS,
    STATUS_INSUFFICIENT_QUESTIONNAIRES,
    STATUS_NO_VALID_QUESTIONNAIRES,
    STATUS_OK,
    STATUS_SINGLE_ITEM,
    STATUS_ZERO_TOTAL_VARIANCE,
    AuditReport,
)

STATE_SCHEMA_VERSION = "scale-audit-state/1"


def _fingerprint(questionnaire_id: str, scores: list[Any], versions: Mapping[str, str]) -> str:
    payload = {
        "questionnaire_id": questionnaire_id,
        "scores": scores,
        "item_versions": dict(sorted(versions.items())),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _catalog_fingerprint(catalog: tuple[ItemIdentity, ...]) -> str:
    payload = [spec.identity_key for spec in catalog]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


class ScaleAuditor:
    """Accumulate complete questionnaires and pairwise item sufficient statistics.

    The covariance state has one accumulator for every item pair, so its size is
    ``O(k²)`` where ``k`` is the number of items.  Questionnaire identity
    fingerprints are kept separately to deduplicate repeated submissions.
    """

    def __init__(
        self,
        items: Any = None,
        *,
        reverse_item_ids: Any = None,
        scale_min: Any = None,
        scale_max: Any = None,
        default_version: str = "default",
    ) -> None:
        self._catalog: tuple[ItemIdentity, ...] = normalize_item_specs(
            items,
            reverse_item_ids=reverse_item_ids,
            scale_min=scale_min,
            scale_max=scale_max,
            default_version=default_version,
        )
        self._default_options = {
            "reverse_item_ids": reverse_item_ids,
            "scale_min": scale_min,
            "scale_max": scale_max,
            "default_version": default_version,
        }
        self._reset_statistics()

    def _reset_statistics(self) -> None:
        k = len(self._catalog)
        self.n_valid = 0
        self.record_count = 0
        self.anonymous_record_count = 0
        self.duplicate_questionnaire_records = 0
        self.duplicate_id_counts: dict[str, int] = Counter()
        self.excluded_questionnaire_count = 0
        self.exclusion_reasons: Counter[str] = Counter()
        self.missing_score_count = 0
        self.reverse_transform_count = 0
        self.reverse_identity_check_count = 0
        self.item_version_check_count = 0
        self.catalog_reconciliation_count = 0
        self.shard_call_count = 0
        self.nonempty_shard_call_count = 0
        self.empty_shard_call_count = 0
        self.shard_record_count = 0
        self.seen_fingerprints: dict[str, str] = {}
        self.sums: list[Any] = [0] * k
        self.squares: list[Any] = [0] * k
        self.pair_products: list[list[Any]] = [[0] * k for _ in range(k)]
        self.item_min: list[Any | None] = [None] * k
        self.item_max: list[Any | None] = [None] * k
        self.finalized = False
        self._report: AuditReport | None = None

    @property
    def catalog(self) -> tuple[ItemIdentity, ...]:
        return self._catalog

    @property
    def item_order(self) -> list[str]:
        return [spec.item_id for spec in self._catalog]

    def reset(self) -> "ScaleAuditor":
        """Clear accumulated records while retaining the verified catalog."""

        self._reset_statistics()
        return self

    def reconcile_catalog(self, specs: Iterable[ItemIdentity]) -> None:
        """Verify a catalog recovered from a shard or recovery snapshot."""

        incoming = tuple(specs)
        by_id = {spec.item_id: spec for spec in self._catalog}
        for spec in incoming:
            existing = by_id.get(spec.item_id)
            if existing is None:
                if self.record_count > 0:
                    raise ItemVersionConflictError(
                        f"new item {spec.item_id!r} appeared after statistics started"
                    )
                self._catalog = (*self._catalog, spec)
                by_id[spec.item_id] = spec
                k = len(self._catalog)
                self.sums.append(0)
                self.squares.append(0)
                self.item_min.append(None)
                self.item_max.append(None)
                for row in self.pair_products:
                    row.append(0)
                self.pair_products.append([0] * k)
            elif existing.identity_key != spec.identity_key:
                raise ItemVersionConflictError(
                    f"recovered item {spec.item_id!r} changed identity: "
                    f"{existing.to_dict()} -> {spec.to_dict()}"
                )
            self.catalog_reconciliation_count += 1

    def _reconcile_payload_catalog(self, shard: Mapping[str, Any]) -> None:
        if not any(key in shard for key in ("items", "item_order", "item_ids")):
            return
        catalog = catalog_from_payload(
            shard,
            fallback_items=self._catalog,
            fallback_reverse_ids=self._default_options["reverse_item_ids"],
            fallback_scale_min=self._default_options["scale_min"],
            fallback_scale_max=self._default_options["scale_max"],
        )
        self.reconcile_catalog(catalog)

    def _check_versions(
        self,
        canonical_versions: Mapping[str, str],
    ) -> None:
        for index, spec in enumerate(self._catalog):
            expected = canonical_versions.get(spec.item_id)
            if expected is None:
                continue
            self.item_version_check_count += 1
            if str(expected) != spec.version:
                raise ItemVersionConflictError(
                    f"item {spec.item_id!r} version mismatch: catalog={spec.version!r} "
                    f"record={expected!r}"
                )

    def feed_record(self, record: Any) -> "ScaleAuditor":
        if self.finalized:
            raise AuditStateError("auditor is finalized; call reset() before feeding more records")

        source_index = self.record_count
        canonical = extract_questionnaire(record, self._catalog, source_index)
        self.record_count += 1
        self.reverse_identity_check_count += len(self._catalog)
        self._check_versions(canonical.item_versions)

        questionnaire_id = canonical.questionnaire_id
        fingerprint = _fingerprint(
            questionnaire_id or f"anonymous-{source_index}",
            canonical.raw_scores,
            canonical.item_versions,
        )

        if questionnaire_id is not None:
            previous = self.seen_fingerprints.get(questionnaire_id)
            if previous is not None:
                if previous != fingerprint:
                    raise DuplicateQuestionnaireError(
                        f"questionnaire {questionnaire_id!r} was repeated with different contents"
                    )
                self.duplicate_questionnaire_records += 1
                self.duplicate_id_counts[questionnaire_id] += 1
                return self
            self.seen_fingerprints[questionnaire_id] = fingerprint
        else:
            self.anonymous_record_count += 1

        if not self._catalog:
            return self

        missing_count = sum(score is None for score in canonical.raw_scores)
        if missing_count:
            self.missing_score_count += missing_count
            self.excluded_questionnaire_count += 1
            self.exclusion_reasons["missing_scores"] += 1
            return self

        values: list[Any] = []
        for index, (spec, raw) in enumerate(zip(self._catalog, canonical.raw_scores)):
            assert raw is not None
            if spec.scale_min is not None and raw < spec.scale_min:
                raise InvalidScoreError(
                    f"questionnaire {questionnaire_id or source_index} item {spec.item_id} "
                    f"score {raw} is below scale minimum {spec.scale_min}"
                )
            if spec.scale_max is not None and raw > spec.scale_max:
                raise InvalidScoreError(
                    f"questionnaire {questionnaire_id or source_index} item {spec.item_id} "
                    f"score {raw} is above scale maximum {spec.scale_max}"
                )
            scored = reverse_score(spec, raw)
            values.append(scored)
            if spec.reverse:
                self.reverse_transform_count += 1

        k = len(self._catalog)
        self.n_valid += 1
        for i, value in enumerate(values):
            self.sums[i] += value
            self.squares[i] += value * value
            if self.item_min[i] is None or value < self.item_min[i]:
                self.item_min[i] = value
            if self.item_max[i] is None or value > self.item_max[i]:
                self.item_max[i] = value
            row_pairs = self.pair_products[i]
            for j in range(i + 1, k):
                row_pairs[j] += value * values[j]

        return self

    def feed_shard(self, shard: Any) -> "ScaleAuditor":
        if self.finalized:
            raise AuditStateError("auditor is finalized; call reset() before feeding more shards")

        self.shard_call_count += 1
        if isinstance(shard, Mapping):
            self._reconcile_payload_catalog(shard)
        records = extract_shard_records(shard)
        if not records:
            self.empty_shard_call_count += 1
            return self

        self.nonempty_shard_call_count += 1
        for record in records:
            self.feed_record(record)
            self.shard_record_count += 1
        return self

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable recovery state."""

        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "catalog_fingerprint": _catalog_fingerprint(self._catalog),
            "catalog": [spec.to_dict() for spec in self._catalog],
            "statistics": {
                "n_valid": self.n_valid,
                "record_count": self.record_count,
                "anonymous_record_count": self.anonymous_record_count,
                "duplicate_questionnaire_records": self.duplicate_questionnaire_records,
                "duplicate_id_counts": dict(self.duplicate_id_counts),
                "excluded_questionnaire_count": self.excluded_questionnaire_count,
                "exclusion_reasons": dict(self.exclusion_reasons),
                "missing_score_count": self.missing_score_count,
                "reverse_transform_count": self.reverse_transform_count,
                "reverse_identity_check_count": self.reverse_identity_check_count,
                "item_version_check_count": self.item_version_check_count,
                "catalog_reconciliation_count": self.catalog_reconciliation_count,
                "shard_call_count": self.shard_call_count,
                "nonempty_shard_call_count": self.nonempty_shard_call_count,
                "empty_shard_call_count": self.empty_shard_call_count,
                "shard_record_count": self.shard_record_count,
                "seen_fingerprints": self.seen_fingerprints,
                "sums": self.sums,
                "squares": self.squares,
                "pair_products": self.pair_products,
                "item_min": self.item_min,
                "item_max": self.item_max,
            },
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        expected_items: Any = None,
    ) -> "ScaleAuditor":
        if snapshot.get("schema_version") != STATE_SCHEMA_VERSION:
            raise AuditStateError("unsupported scale audit snapshot version")
        catalog = normalize_item_specs(snapshot.get("catalog") or [])
        stored_fingerprint = snapshot.get("catalog_fingerprint")
        if stored_fingerprint is not None and stored_fingerprint != _catalog_fingerprint(catalog):
            raise AuditStateError("snapshot catalog fingerprint does not match its item identities")
        if expected_items is not None:
            expected_catalog = normalize_item_specs(expected_items)
            if [spec.identity_key for spec in expected_catalog] != [
                spec.identity_key for spec in catalog
            ]:
                raise ItemVersionConflictError(
                    "recovery catalog identity differs from the verified snapshot catalog"
                )
        auditor = cls(catalog)
        state = snapshot.get("statistics") or {}
        for field_name in (
            "n_valid",
            "record_count",
            "anonymous_record_count",
            "duplicate_questionnaire_records",
            "excluded_questionnaire_count",
            "missing_score_count",
            "reverse_transform_count",
            "reverse_identity_check_count",
            "item_version_check_count",
            "catalog_reconciliation_count",
            "shard_call_count",
            "nonempty_shard_call_count",
            "empty_shard_call_count",
            "shard_record_count",
        ):
            if field_name in state:
                setattr(auditor, field_name, state[field_name])
        auditor.duplicate_id_counts = Counter(state.get("duplicate_id_counts") or {})
        auditor.exclusion_reasons = Counter(state.get("exclusion_reasons") or {})
        auditor.seen_fingerprints = dict(state.get("seen_fingerprints") or {})
        auditor.sums = list(state.get("sums") or [0] * len(catalog))
        auditor.squares = list(state.get("squares") or [0] * len(catalog))
        auditor.pair_products = [list(row) for row in (state.get("pair_products") or [])]
        auditor.item_min = list(state.get("item_min") or [None] * len(catalog))
        auditor.item_max = list(state.get("item_max") or [None] * len(catalog))
        k = len(catalog)
        if len(auditor.sums) != k or len(auditor.squares) != k:
            raise AuditStateError("snapshot sufficient-statistic dimensions do not match catalog")
        if len(auditor.pair_products) != k or any(len(row) != k for row in auditor.pair_products):
            raise AuditStateError("snapshot pair state is not a k by k matrix")
        return auditor

    def finish(self) -> AuditReport:
        if self._report is not None:
            return self._report
        self.finalized = True
        self._report = self._build_report()
        return self._report

    def _build_report(self) -> AuditReport:
        catalog = self._catalog
        k = len(catalog)
        n = self.n_valid
        warnings: list[str] = []

        reverse_specs = [spec for spec in catalog if spec.reverse]
        reverse_ids = [spec.item_id for spec in reverse_specs]
        item_versions = {spec.item_id: spec.version for spec in catalog}
        identity_fingerprint = _catalog_fingerprint(catalog)

        sample_cov: list[list[float | None]]
        population_cov: list[list[float | None]]
        item_variances: list[float | None]
        total_variance: float | None = None
        population_total_variance: float | None = None
        coefficient: float | None = None
        coefficient_name: str | None = "cronbach_alpha"
        covariance_ddof: int | None = None
        total_ddof: int | None = None
        status = STATUS_OK
        constant_ids = [
            spec.item_id
            for index, spec in enumerate(catalog)
            if n >= 2 and self.item_min[index] is not None and self.item_min[index] == self.item_max[index]
        ]

        if k == 0:
            status = STATUS_EMPTY_ITEMS
            coefficient_name = None
            sample_cov = []
            population_cov = []
            item_variances = []
            warnings.append("No item definitions were supplied; Cronbach alpha is undefined.")
        elif n == 0:
            status = STATUS_NO_VALID_QUESTIONNAIRES
            coefficient_name = None
            sample_cov = [[None] * k for _ in range(k)]
            population_cov = [[None] * k for _ in range(k)]
            item_variances = [None] * k
            warnings.append(
                "No complete questionnaire remains after missing-score and duplicate handling."
            )
            if self.missing_score_count:
                warnings.append(f"{self.missing_score_count} missing rating(s) were excluded.")
        elif n == 1:
            status = STATUS_INSUFFICIENT_QUESTIONNAIRES
            coefficient_name = None
            covariance_ddof = 1
            total_ddof = 1
            sample_cov = [[None] * k for _ in range(k)]
            population_cov = [[0.0] * k for _ in range(k)]
            item_variances = [None] * k
            population_total_variance = 0.0
            total_variance = None
            warnings.append("At least two complete questionnaires are required for sample covariance and alpha.")
        elif k == 1:
            status = STATUS_SINGLE_ITEM
            coefficient = None
            coefficient_name = None
            covariance_ddof = 1
            total_ddof = 1
            variance_num = n * self.squares[0] - self.sums[0] ** 2
            sample_variance = float(variance_num / (n * (n - 1)))
            population_variance = float(variance_num / (n * n))
            item_variances = [sample_variance]
            sample_cov = [[sample_variance]]
            population_cov = [[population_variance]]
            total_variance = sample_variance
            population_total_variance = population_variance
            warnings.append("A single item cannot define Cronbach alpha; no coefficient was fabricated.")
            if constant_ids:
                warnings.append(f"Constant item: {', '.join(constant_ids)}.")
        else:
            covariance_ddof = 1
            total_ddof = 1
            variance_numbers: list[Any] = []
            cross_numbers: list[Any] = []
            sample_cov = [[None] * k for _ in range(k)]
            population_cov = [[None] * k for _ in range(k)]
            item_variances = []

            for i in range(k):
                variance_num = n * self.squares[i] - self.sums[i] ** 2
                variance_numbers.append(variance_num)
                sample_variance = float(variance_num / (n * (n - 1)))
                population_variance = float(variance_num / (n * n))
                item_variances.append(sample_variance)
                sample_cov[i][i] = sample_variance
                population_cov[i][i] = population_variance

            for i in range(k):
                for j in range(i + 1, k):
                    cross_num = n * self.pair_products[i][j] - self.sums[i] * self.sums[j]
                    cross_numbers.append(cross_num)
                    sample_value = float(cross_num / (n * (n - 1)))
                    population_value = float(cross_num / (n * n))
                    sample_cov[i][j] = sample_cov[j][i] = sample_value
                    population_cov[i][j] = population_cov[j][i] = population_value

            total_number = sum(variance_numbers) + 2 * sum(cross_numbers)
            total_variance = float(total_number / (n * (n - 1)))
            population_total_variance = float(total_number / (n * n))

            if total_number == 0 or total_variance <= 0.0:
                status = STATUS_ZERO_TOTAL_VARIANCE
                coefficient = None
                coefficient_name = "cronbach_alpha"
                warnings.append(
                    "Total score variance is zero; Cronbach alpha has no finite denominator."
                )
            else:
                alpha_ratio = (total_number - sum(variance_numbers)) / total_number
                coefficient = float((k / (k - 1)) * alpha_ratio)
                status = STATUS_OK
                if constant_ids:
                    warnings.append(
                        "Constant item(s) retained in identity order and alpha calculation: "
                        + ", ".join(constant_ids)
                        + "."
                    )
                if coefficient < 0:
                    warnings.append(
                        "Cronbach alpha is negative. Verify reverse-item identity, version, "
                        "and recoding range before interpreting reliability."
                    )

        if self.missing_score_count:
            warnings.append(
                f"{self.missing_score_count} missing rating(s) were not imputed or merged; "
                "only complete questionnaires enter the coefficient."
            )
        if self.duplicate_questionnaire_records:
            warnings.append(
                f"{self.duplicate_questionnaire_records} exact duplicate questionnaire record(s) "
                "were collapsed by questionnaire identity."
            )

        duplicate_ids = sorted(self.duplicate_id_counts)
        shard_status = {
            "shard_calls": self.shard_call_count,
            "nonempty_shard_calls": self.nonempty_shard_call_count,
            "empty_shard_calls": self.empty_shard_call_count,
            "shard_records": self.shard_record_count,
            "record_calls": self.record_count,
            "catalog_reconciliations": self.catalog_reconciliation_count,
        }

        return AuditReport(
            schema_version=SCHEMA_VERSION,
            status=status,
            coefficient_name=coefficient_name,
            coefficient=coefficient,
            coefficient_convention=(
                "Cronbach alpha from catalog-ordered reverse-scored ratings; "
                "complete-case questionnaires; sample covariance ddof=1"
            ),
            item_order=list(self.item_order),
            reverse_item_ids=reverse_ids,
            reverse_items=[spec.to_dict() for spec in reverse_specs],
            item_versions=item_versions,
            constant_item_ids=constant_ids,
            item_variances=item_variances,
            item_covariance=sample_cov,
            covariance_ddof=covariance_ddof,
            population_item_covariance=population_cov,
            population_covariance_ddof=0,
            total_variance=total_variance,
            total_variance_ddof=total_ddof,
            population_total_variance=population_total_variance,
            valid_questionnaire_count=self.n_valid,
            unique_questionnaire_count=len(self.seen_fingerprints) + self.anonymous_record_count,
            raw_questionnaire_records=self.record_count,
            duplicate_questionnaire_records=self.duplicate_questionnaire_records,
            duplicate_questionnaire_ids=duplicate_ids,
            excluded_questionnaire_count=self.excluded_questionnaire_count,
            exclusion_reasons=dict(self.exclusion_reasons),
            missing_score_count=self.missing_score_count,
            reverse_transform_count=self.reverse_transform_count,
            reverse_identity_check_count=self.reverse_identity_check_count,
            item_version_check_count=self.item_version_check_count,
            catalog_reconciliation_count=self.catalog_reconciliation_count,
            pair_accumulator_count=k * (k - 1) // 2,
            pair_state_complexity="O(k^2) pair sums plus O(k) item sums",
            shard_status=shard_status,
            warnings=warnings,
            identity_fingerprint=identity_fingerprint,
        )


def audit_scale(
    questionnaires: Iterable[Any],
    *,
    items: Any = None,
    reverse_item_ids: Any = None,
    scale_min: Any = None,
    scale_max: Any = None,
) -> AuditReport:
    """Audit an in-memory iterable of complete questionnaire records."""

    auditor = ScaleAuditor(
        items,
        reverse_item_ids=reverse_item_ids,
        scale_min=scale_min,
        scale_max=scale_max,
    )
    for questionnaire in questionnaires:
        auditor.feed_record(questionnaire)
    return auditor.finish()


def audit_shards(
    shards: Iterable[Any],
    *,
    items: Any = None,
    reverse_item_ids: Any = None,
    scale_min: Any = None,
    scale_max: Any = None,
) -> AuditReport:
    """Feed shards in any arrival order and return the order-independent report."""

    auditor = ScaleAuditor(
        items,
        reverse_item_ids=reverse_item_ids,
        scale_min=scale_min,
        scale_max=scale_max,
    )
    for shard in shards:
        auditor.feed_shard(shard)
    return auditor.finish()


def audit_payload(payload: Any, *, items: Any = None) -> AuditReport:
    """Audit a JSON-like whole payload containing catalog and questionnaires."""

    if isinstance(payload, Mapping):
        catalog = catalog_from_payload(payload, fallback_items=items)
        records = questionnaires_from_payload(payload)
    else:
        catalog = normalize_item_specs(items)
        records = questionnaires_from_payload(payload)
    auditor = ScaleAuditor(catalog)
    for record in records:
        auditor.feed_record(record)
    return auditor.finish()


def close_float(value: float | None, reference: float | None, *, tolerance: float = 1e-12) -> bool:
    if value is None or reference is None:
        return value is reference
    if not math.isfinite(value) or not math.isfinite(reference):
        return value == reference
    scale = max(1.0, abs(value), abs(reference))
    return abs(value - reference) <= tolerance * scale
