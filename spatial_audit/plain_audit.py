"""High-throughput kernel for canonical in-memory grid batches.

This path handles the common schema used by batch references and benchmarks:
canonical cell objects with id/row/col/value and simple source/target/weight
adjacency records. It uses one dictionary per unique physical pair and direct
array aggregation. All semantic edge cases still use the same formulas and
report contract as the general ledger path.
"""

from __future__ import annotations

import math
from typing import Any

from .options import AuditOptions
from .significance import STATUS_ZH, analytic_moment_report, significance_report


PLAIN_CELL_KEYS = {"id", "row", "col", "value"}
PLAIN_EDGE_KEYS = {"source", "target", "weight"}


class PlainBatchUnsupported(Exception):
    """Raised when the canonical kernel cannot represent a batch."""


def is_plain_grid_payload(payload: dict[str, Any], options: AuditOptions) -> bool:
    if options.include_boundary_edges or options.include_weight_entries:
        return False
    if options.boundary_scope != "auto":
        return False
    if not isinstance(payload, dict):
        return False
    if any(key in payload for key in ("shards", "batches", "parts", "fragments")):
        return False
    cells = payload.get("cells")
    edges = payload.get("adjacency")
    if not isinstance(cells, list) or not isinstance(edges, list):
        return False

    seen_cell_ids: set[Any] = set()
    for cell in cells:
        if not isinstance(cell, dict) or not {"id"}.issubset(cell.keys()):
            return False
        if not cell.keys() <= PLAIN_CELL_KEYS:
            return False
        cell_id = cell["id"]
        if cell_id in seen_cell_ids:
            return False
        seen_cell_ids.add(cell_id)

    for edge in edges:
        if not isinstance(edge, dict):
            return False
        if not {"source", "target"}.issubset(edge.keys()):
            return False
        if not edge.keys() <= PLAIN_EDGE_KEYS:
            return False
    return True


def _coordinate(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _degenerate(code: str, reason: str) -> dict[str, Any]:
    return {
        "method": "not_computed",
        "status_code": code,
        "status_zh": STATUS_ZH[code],
        "alpha": None,
        "z_score": None,
        "p_value_two_sided": None,
        "reason": reason,
    }


def audit_plain_grid(payload: dict[str, Any], options: AuditOptions) -> dict[str, Any]:
    cells = payload["cells"]
    edges = payload["adjacency"]

    cell_index: dict[Any, int] = {}
    ordered_ids: list[Any] = []
    rows: list[int | None] = []
    cols: list[int | None] = []
    values: list[float] = []
    valid_cells: list[bool] = []
    missing_count = 0

    for cell in cells:
        if not isinstance(cell, dict):
            raise PlainBatchUnsupported("cell is not an object")
        cell_id = cell["id"]
        if not cell.keys() <= PLAIN_CELL_KEYS:
            raise PlainBatchUnsupported("cell contains aliases or optional metadata")
        if cell_id in cell_index:
            raise PlainBatchUnsupported("duplicate cell identity")
        index = len(ordered_ids)
        cell_index[cell_id] = index
        ordered_ids.append(cell_id)
        row_raw = cell.get("row")
        col_raw = cell.get("col")
        rows.append(row_raw if type(row_raw) is int else _coordinate(row_raw))
        cols.append(col_raw if type(col_raw) is int else _coordinate(col_raw))
        raw_value = cell.get("value")
        if raw_value is None or isinstance(raw_value, bool):
            values.append(0.0)
            valid_cells.append(False)
            missing_count += 1
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise
        if not math.isfinite(value):
            values.append(0.0)
            valid_cells.append(False)
            missing_count += 1
        else:
            values.append(value)
            valid_cells.append(True)

    pair_weights: dict[tuple[int, int], float] = {}
    raw_edge_count = len(edges)
    unresolved: set[Any] = set()

    for edge in edges:
        if not isinstance(edge, dict) or not edge.keys() <= PLAIN_EDGE_KEYS:
            raise PlainBatchUnsupported("edge contains aliases or verification metadata")
        source = edge["source"]
        target = edge["target"]
        source_index = cell_index.get(source)
        target_index = cell_index.get(target)
        if source_index is None or target_index is None:
            raise PlainBatchUnsupported("unresolved adjacency endpoint")
        raw_weight = edge.get("weight", 1.0)
        weight = float(raw_weight)
        if not math.isfinite(weight):
            raise ValueError("adjacency weight must be finite")
        key = (
            (source_index, target_index)
            if source_index <= target_index
            else (target_index, source_index)
        )
        existing = pair_weights.get(key)
        if existing is not None and existing != weight:
            raise PlainBatchUnsupported(
                "different weights on a physical pair may represent asymmetric directed adjacency"
            )
        pair_weights[key] = weight

    row_coordinates = [row for row in rows if row is not None]
    col_coordinates = [col for col in cols if col is not None]
    has_envelope = bool(row_coordinates and col_coordinates)
    min_row = min(row_coordinates) if row_coordinates else None
    max_row = max(row_coordinates) if row_coordinates else None
    min_col = min(col_coordinates) if col_coordinates else None
    max_col = max(col_coordinates) if col_coordinates else None

    outer_count = incident_count = coordinate_verified = 0
    mismatch_count = 0
    mismatches: list[dict[str, Any]] = []
    for left, right in pair_weights:
        left_row, left_col = rows[left], cols[left]
        right_row, right_col = rows[right], cols[right]
        if None in (left_row, left_col, right_row, right_col):
            continue
        assert left_row is not None and left_col is not None
        assert right_row is not None and right_col is not None
        delta_row = right_row - left_row
        delta_col = right_col - left_col
        distance = abs(delta_row) + abs(delta_col)
        orthogonal = distance == 1
        diagonal = abs(delta_row) == 1 and abs(delta_col) == 1
        if orthogonal or diagonal:
            coordinate_verified += 1
        if not orthogonal and not diagonal:
            mismatch_count += 1
            mismatches.append(
                {
                    "type": "coordinate_adjacency_mismatch",
                    "source": ordered_ids[left],
                    "target": ordered_ids[right],
                    "row_delta": delta_row,
                    "col_delta": delta_col,
                }
            )
        if orthogonal and has_envelope:
            assert min_row is not None and max_row is not None
            assert min_col is not None and max_col is not None
            same_outer_row = left_row == right_row and left_row in (min_row, max_row)
            same_outer_col = left_col == right_col and left_col in (min_col, max_col)
            outer = (
                (same_outer_row and abs(left_col - right_col) == 1)
                or (same_outer_col and abs(left_row - right_row) == 1)
            )
            if outer:
                outer_count += 1
            if (
                left_row in (min_row, max_row)
                or right_row in (min_row, max_row)
                or left_col in (min_col, max_col)
                or right_col in (min_col, max_col)
            ):
                incident_count += 1

    self_loop_count = sum(left == right for left, right in pair_weights)
    excluded_missing_entries = 2 * sum(
        1
        for left, right in pair_weights
        if left != right and not (valid_cells[left] and valid_cells[right])
    )

    valid_positions = [index for index, is_valid in enumerate(valid_cells) if is_valid]
    n_valid = len(valid_positions)
    warnings: list[str] = []

    if not cells:
        status_code = "empty_grid"
        significance = _degenerate("empty_grid", "no cell records were supplied")
        moran_i: float | None = None
        moran_dict: dict[str, Any] = {
            "value": None,
            "n": 0,
            "reason": "empty_valid_grid",
        }
    elif n_valid == 0:
        status_code = "missing_only"
        significance = _degenerate(
            "missing_only", "every supplied cell is missing or non-finite"
        )
        moran_i = None
        moran_dict = {"value": None, "n": 0, "reason": "all_cells_missing_or_invalid"}
    elif n_valid == 1:
        status_code = "single_cell"
        significance = _degenerate(
            "single_cell", "Moran's I needs at least two valid cells"
        )
        moran_i = None
        moran_dict = {"value": None, "n": 1, "reason": "single_valid_cell"}
    else:
        valid_values = [values[index] for index in valid_positions]
        mean = math.fsum(valid_values) / n_valid
        centered = [0.0] * len(cells)
        for index in valid_positions:
            centered[index] = values[index] - mean
        denominator = math.fsum(centered[index] ** 2 for index in valid_positions)

        included_pairs = [
            key
            for key in pair_weights
            if key[0] != key[1]
            and valid_cells[key[0]]
            and valid_cells[key[1]]
        ]
        if excluded_missing_entries:
            warnings.append(
                f"{excluded_missing_entries} symmetric weight entries touch missing or invalid cells and were excluded from Moran's I"
            )
        if self_loop_count:
            warnings.append(f"{self_loop_count} self-loop physical pairs were excluded")

        if denominator == 0.0:
            status_code = "constant_values"
            significance = _degenerate(
                "constant_values", "valid values have zero centered sum of squares"
            )
            moran_i = None
            moran_dict = {
                "value": None,
                "n": n_valid,
                "mean": mean,
                "denominator": denominator,
                "reason": "constant_values_have_zero_variance",
            }
        elif not included_pairs:
            status_code = "no_valid_adjacency"
            significance = _degenerate(
                "no_valid_adjacency", "no valid non-self adjacency pairs"
            )
            moran_i = None
            moran_dict = {"value": None, "n": n_valid, "reason": "no_valid_adjacency"}
        else:
            pair_weight_sum = math.fsum(pair_weights[key] for key in included_pairs)
            numerator = math.fsum(
                2.0
                * pair_weights[key]
                * centered[key[0]]
                * centered[key[1]]
                for key in included_pairs
            )
            moran_i = n_valid * numerator / (2.0 * pair_weight_sum * denominator)
            s0 = 2.0 * pair_weight_sum

            if n_valid <= options.exact_permutation_limit:
                compact_index = {
                    cell_index_position: position
                    for position, cell_index_position in enumerate(valid_positions)
                }
                compact_weights: dict[tuple[int, int], float] = {}
                for left, right in included_pairs:
                    a = compact_index[left]
                    b = compact_index[right]
                    weight = pair_weights[(left, right)]
                    compact_weights[(a, b)] = weight
                    compact_weights[(b, a)] = weight
                significance = significance_report(
                    valid_values, compact_weights, moran_i, options
                )
            else:
                degrees = [0.0] * len(cells)
                s1_terms: list[float] = []
                for left, right in included_pairs:
                    weight = pair_weights[(left, right)]
                    degrees[left] += weight
                    degrees[right] += weight
                    s1_terms.append(4.0 * weight * weight)
                s1 = math.fsum(s1_terms)
                s2 = 4.0 * math.fsum(
                    degrees[index] ** 2 for index in valid_positions
                )
                fourth_sum = math.fsum(
                    centered[index] ** 4 for index in valid_positions
                )
                b2 = n_valid * fourth_sum / (denominator * denominator)
                significance = analytic_moment_report(
                    n=n_valid,
                    s0=s0,
                    s1=s1,
                    s2=s2,
                    b2=b2,
                    observed_i=moran_i,
                    alpha=options.alpha,
                )
            status_code = str(significance["status_code"])
            moran_dict = {
                "value": moran_i,
                "n": n_valid,
                "mean": mean,
                "centered_sum_of_squares": denominator,
                "weighted_cross_product": numerator,
                "weight_sum_s0": s0,
                "used_weight_entries": 2 * len(included_pairs),
                "formula": "n / S0 * sum(w_ij z_i z_j) / sum(z_i^2)",
                "reason": None,
            }

    duplicate_physical_records = max(0, raw_edge_count - len(pair_weights))
    if duplicate_physical_records:
        warnings.append(
            f"{duplicate_physical_records} repeated physical adjacency records were deduplicated"
        )
    if mismatch_count:
        warnings.append("boundary or direction verification found contradictions")
    if unresolved:
        warnings.append("some adjacency endpoints have no matching cell record")

    fingerprint_mix = 0
    for (left, right), weight in pair_weights.items():
        fingerprint_mix ^= (
            (left * 1_000_003 + right * 9_176_531 + int(round(weight * 1_000_000)))
            & 0xFFFFFFFFFFFFFFFF
        )
    fingerprint = f"{fingerprint_mix:016x}"
    supplied_identity = payload.get("weights_id") or payload.get("weight_id")
    if supplied_identity is None and isinstance(payload.get("weights"), dict):
        supplied_identity = payload["weights"].get("id")
    weight_identity = str(supplied_identity) if supplied_identity is not None else f"weight-matrix-{fingerprint}"

    verification_status = "mismatch" if mismatch_count or unresolved else "passed"
    audit_status = "completed"
    if warnings:
        audit_status = "completed_with_warnings"
    if options.strict and verification_status == "mismatch":
        audit_status = "verification_failed"

    boundary_report = {
        "count": outer_count,
        "scope": "outer_perimeter",
        "definition": "unique axis-adjacent edge lying on the coordinate-grid outer perimeter",
        "unique_physical_edges": len(pair_weights),
        "declared_boundary_edge_count": 0,
        "cross_shard_boundary_edge_count": 0,
        "outer_perimeter_edge_count": outer_count,
        "boundary_incident_edge_count": incident_count,
        "coordinate_verified_edge_count": coordinate_verified,
        "raw_boundary_record_count": 0,
        "duplicate_boundary_record_count": 0,
        "duplicate_boundary_groups": 0,
        "unresolved_endpoints": sorted(unresolved, key=str),
        "direction_mismatches": [],
        "mismatches": mismatches,
        "verification_status": verification_status,
        "boundary_edges": [],
        "all_edge_checks": [],
    }

    counts = {
        "cell_records": len(cells),
        "raw_cell_records": len(cells),
        "duplicate_cell_records": 0,
        "valid_cells": n_valid,
        "missing_cells": missing_count,
        "raw_edge_records": raw_edge_count,
        "unique_physical_edges": len(pair_weights),
        "unique_weight_entries": 2 * len(pair_weights),
        "exact_duplicate_edge_records": duplicate_physical_records,
        "shard_count": 0,
        "unresolved_endpoint_count": len(unresolved),
        "weight_entries_without_valid_endpoint": excluded_missing_entries,
        "self_loop_weight_entries": self_loop_count,
        "used_valid_weight_entries": moran_dict.get("used_weight_entries", 0),
        "excluded_missing_endpoint_entries": excluded_missing_entries,
    }

    return {
        "schema_version": "spatial-audit/1.0",
        "audit_status": audit_status,
        "morans_i": moran_i,
        "自相关值": moran_i,
        "adjacency_weight_identity": weight_identity,
        "邻接权重身份": weight_identity,
        "boundary_edge_count": outer_count,
        "边界边数": outer_count,
        "valid_cell_count": n_valid,
        "有效格数": n_valid,
        "significance_status": status_code,
        "显著性状态": STATUS_ZH[status_code],
        "significance_status_zh": STATUS_ZH[status_code],
        "status_reason": significance.get("reason"),
        "counts": counts,
        "adjacency_weights": {
            "identity": weight_identity,
            "supplied_identity": supplied_identity,
            "fingerprint": fingerprint,
            "convention": "canonical symmetric physical-pair kernel",
            "directed_entries_after_merge": counts["unique_weight_entries"],
            "weight_sum_s0": 2.0 * math.fsum(pair_weights.values()),
        },
        "boundary": boundary_report,
        "moran": moran_dict,
        "significance": significance,
        "data_quality": {
            "warnings": warnings,
            "boundary_verification_status": verification_status,
            "plain_kernel": True,
        },
        "options": {
            "alpha": options.alpha,
            "significance_method": options.significance_method,
            "boundary_scope": options.boundary_scope,
            "seed": options.seed,
        },
    }
