"""End-to-end spatial autocorrelation audit entry points."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .boundary import audit_boundaries
from .fast_audit import audit_payload_fast
from .ledger import Ledger
from .moran import compute_moran
from .options import AuditOptions, coerce_options
from .significance import STATUS_ZH, significance_report


SCHEMA_VERSION = "spatial-audit/1.0"


class SpatialAuditor:
    """Stateful merger for streamed cells and adjacency shards.

    The internal maps grow with unique cells and unique weight relations.
    Repeated shard records only update counters and deduplication keys.
    """

    def __init__(self, options: AuditOptions | None = None) -> None:
        self.options = options or AuditOptions()
        self.ledger = Ledger(self.options)

    def add_payload(self, payload: dict[str, Any]) -> None:
        self.ledger.add_payload(payload)

    def add_shard(self, shard: dict[str, Any]) -> None:
        self.ledger.add_shard(shard)

    def add_cell(self, cell: dict[str, Any], shard_id: str | None = None) -> None:
        self.ledger.add_cell(cell, shard_id)

    def add_edge(self, edge: dict[str, Any], shard_id: str | None = None) -> None:
        self.ledger.add_edge(edge, shard_id)

    def report(self) -> dict[str, Any]:
        return build_report(self.ledger, self.options)


def audit_payload(
    payload: dict[str, Any],
    options: AuditOptions | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Merge one batch or a payload containing ``shards`` and audit it."""
    resolved_options = coerce_options(options, **overrides)
    return audit_payload_fast(payload, resolved_options)


def audit_shards(
    shards: list[dict[str, Any]],
    options: AuditOptions | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Merge out-of-order shard payloads and return the whole-batch report."""
    return audit_payload({"shards": list(shards)}, options, **overrides)


def _weight_fingerprint(entries: dict[tuple[Any, Any], float]) -> str:
    canonical = [
        {
            "source": str(source),
            "target": str(target),
            "weight": weight,
        }
        for (source, target), weight in entries.items()
    ]
    canonical.sort(key=lambda item: (item["source"], item["target"]))
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _degenerate_significance(code: str, reason: str) -> dict[str, Any]:
    return {
        "method": "not_computed",
        "status_code": code,
        "status_zh": STATUS_ZH[code],
        "alpha": None,
        "z_score": None,
        "p_value_two_sided": None,
        "reason": reason,
    }


def build_report(ledger: Ledger, options: AuditOptions) -> dict[str, Any]:
    weight_entries = ledger.finalize_weight_entries()
    boundary = audit_boundaries(ledger, options)

    canonical_cells = ledger.canonical_cells()
    valid_cells = [
        cell for cell in canonical_cells if cell.valid and cell.value is not None
    ]
    valid_index = {cell.cell_id: index for index, cell in enumerate(valid_cells)}
    values = [cell.value for cell in valid_cells]  # type: ignore[misc]

    valid_weights: dict[tuple[int, int], float] = {}
    excluded_missing_endpoint_entries = 0
    excluded_self_loop_entries = 0
    for (source, target), weight in weight_entries.items():
        if source == target:
            excluded_self_loop_entries += 1
            continue
        if source not in valid_index or target not in valid_index:
            excluded_missing_endpoint_entries += 1
            continue
        valid_weights[(valid_index[source], valid_index[target])] = weight

    moran = compute_moran(values, valid_weights)

    if not ledger.cells:
        significance = _degenerate_significance(
            "empty_grid", "no cell records were supplied"
        )
        status_code = "empty_grid"
    elif not valid_cells:
        significance = _degenerate_significance(
            "missing_only", "every supplied cell is missing or non-finite"
        )
        status_code = "missing_only"
    elif len(valid_cells) == 1:
        significance = _degenerate_significance(
            "single_cell", "Moran's I needs at least two valid cells"
        )
        status_code = "single_cell"
    elif moran.reason == "constant_values_have_zero_variance":
        significance = _degenerate_significance(
            "constant_values", "valid values have zero centered sum of squares"
        )
        status_code = "constant_values"
    elif moran.value is None:
        significance = _degenerate_significance(
            "no_valid_adjacency",
            moran.reason or "no computable weighted adjacency",
        )
        status_code = "no_valid_adjacency"
    else:
        significance = significance_report(
            values,
            valid_weights,
            moran.value,
            options,
        )
        status_code = str(significance["status_code"])

    counts = ledger.counts(valid_index)
    counts["used_valid_weight_entries"] = len(valid_weights)
    counts["excluded_missing_endpoint_entries"] = excluded_missing_endpoint_entries
    counts["excluded_self_loop_entries"] = excluded_self_loop_entries

    fingerprint = _weight_fingerprint(weight_entries)
    weight_identity = ledger.weights_identity or f"weight-matrix-{fingerprint}"

    warnings: list[str] = []
    if ledger.shard_weight_identities:
        warnings.append(
            "multiple adjacency weight identities were seen: "
            + ", ".join(sorted(set(ledger.shard_weight_identities)))
        )
    if counts["duplicate_cell_records"]:
        warnings.append(
            f"{counts['duplicate_cell_records']} duplicate cell records were merged by cell identity"
        )
    if counts["exact_duplicate_edge_records"]:
        warnings.append(
            f"{counts['exact_duplicate_edge_records']} exact duplicate adjacency records were deduplicated"
        )
    if excluded_missing_endpoint_entries:
        warnings.append(
            f"{excluded_missing_endpoint_entries} weight entries touch missing or invalid cells and were excluded from Moran's I"
        )
    if excluded_self_loop_entries:
        warnings.append(f"{excluded_self_loop_entries} self-loop weight entries were excluded")
    if boundary["verification_status"] == "mismatch":
        warnings.append("boundary or direction verification found contradictions")
    if boundary["unresolved_endpoints"]:
        warnings.append("some adjacency endpoints have no matching cell record")

    audit_status = "completed"
    if warnings:
        audit_status = "completed_with_warnings"
    if options.strict and boundary["verification_status"] == "mismatch":
        audit_status = "verification_failed"

    weight_report: dict[str, Any] = {
        "identity": weight_identity,
        "supplied_identity": ledger.weights_identity,
        "fingerprint": fingerprint,
        "convention": "explicit directed entries are preserved; lone undirected pairs contribute both directions",
        "directed_entries_after_merge": len(weight_entries),
        "weight_sum_s0": math.fsum(weight_entries.values()),
    }
    if options.include_weight_entries:
        weight_report["entries"] = [
            {"source": source, "target": target, "weight": weight}
            for (source, target), weight in sorted(
                weight_entries.items(),
                key=lambda item: (str(item[0][0]), str(item[0][1])),
            )
        ]

    return {
        "schema_version": SCHEMA_VERSION,
        "audit_status": audit_status,
        "morans_i": moran.value,
        "自相关值": moran.value,
        "adjacency_weight_identity": weight_identity,
        "邻接权重身份": weight_identity,
        "boundary_edge_count": int(boundary["count"]),
        "边界边数": int(boundary["count"]),
        "valid_cell_count": len(valid_cells),
        "有效格数": len(valid_cells),
        "significance_status": status_code,
        "显著性状态": STATUS_ZH[status_code],
        "significance_status_zh": STATUS_ZH[status_code],
        "status_reason": significance.get("reason"),
        "counts": counts,
        "adjacency_weights": weight_report,
        "boundary": boundary,
        "moran": moran.to_dict(),
        "significance": significance,
        "data_quality": {
            "warnings": warnings,
            "boundary_verification_status": boundary["verification_status"],
        },
        "options": {
            "alpha": options.alpha,
            "significance_method": options.significance_method,
            "boundary_scope": options.boundary_scope,
            "seed": options.seed,
        },
    }
