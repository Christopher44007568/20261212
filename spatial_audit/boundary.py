"""Boundary deduplication and coordinate/direction verification."""

from __future__ import annotations

import math
from typing import Any

from .ledger import EdgeState, Ledger
from .options import AuditOptions


COMPASS_DIRECTIONS: dict[tuple[int, int], str] = {
    (-1, 0): "north",
    (1, 0): "south",
    (0, -1): "west",
    (0, 1): "east",
    (-1, -1): "northwest",
    (-1, 1): "northeast",
    (1, -1): "southwest",
    (1, 1): "southeast",
}

DIRECTION_ALIASES = {
    "n": "north",
    "north": "north",
    "s": "south",
    "south": "south",
    "w": "west",
    "west": "west",
    "e": "east",
    "east": "east",
    "nw": "northwest",
    "northwest": "northwest",
    "ne": "northeast",
    "northeast": "northeast",
    "sw": "southwest",
    "southwest": "southwest",
    "se": "southeast",
    "southeast": "southeast",
    "上": "north",
    "下": "south",
    "左": "west",
    "右": "east",
}


def _coordinates(ledger: Ledger) -> tuple[int | None, int | None, int | None, int | None]:
    rows = [cell.row for cell in ledger.cells.values() if cell.row is not None]
    cols = [cell.col for cell in ledger.cells.values() if cell.col is not None]
    if not rows or not cols:
        return None, None, None, None
    return min(rows), max(rows), min(cols), max(cols)


def _normalize_direction(label: str) -> str:
    text = label.strip().lower().replace(" ", "_").replace("-", "_")
    return DIRECTION_ALIASES.get(text, text)


def audit_boundaries(ledger: Ledger, options: AuditOptions) -> dict[str, Any]:
    min_row, max_row, min_col, max_col = _coordinates(ledger)
    has_coordinate_envelope = all(value is not None for value in (min_row, max_row, min_col, max_col))

    edge_checks: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    direction_mismatches: list[dict[str, Any]] = []

    declared_count = 0
    cross_shard_count = 0
    outer_perimeter_count = 0
    boundary_incident_count = 0
    coordinate_verified_count = 0
    raw_boundary_record_count = 0
    duplicate_boundary_record_count = 0
    accepted_edges: list[dict[str, Any]] = []

    has_declared_boundary_intent = False
    for edge in ledger.edges.values():
        intent = (
            edge.boundary_record_count > 0
            or edge.cross_shard_flag_count > 0
            or len(edge.shard_ids) > 1
        )
        has_declared_boundary_intent = has_declared_boundary_intent or intent

    scope = options.boundary_scope
    if scope == "auto":
        scope = "declared" if has_declared_boundary_intent else "outer_perimeter"

    scope_definitions = {
        "declared": "unique edge carrying a boundary, cross-shard, or repeated-shard assertion",
        "outer_perimeter": "unique axis-adjacent edge lying on the coordinate-grid outer perimeter",
        "all": "union of declared boundary intent and coordinate outer-perimeter edges",
    }
    definition = scope_definitions[scope]

    for edge in sorted(ledger.edges.values(), key=lambda item: item.pair_key):
        left_cell = ledger.cells.get(edge.source_id)
        right_cell = ledger.cells.get(edge.target_id)
        left_row = left_cell.row if left_cell is not None else None
        left_col = left_cell.col if left_cell is not None else None
        right_row = right_cell.row if right_cell is not None else None
        right_col = right_cell.col if right_cell is not None else None

        coordinate_status = "missing_coordinates"
        dr: int | None = None
        dc: int | None = None
        orthogonal = False
        diagonal = False
        outer_perimeter = False
        incident_outer = False

        if all(value is not None for value in (left_row, left_col, right_row, right_col)):
            assert left_row is not None and left_col is not None
            assert right_row is not None and right_col is not None
            dr = right_row - left_row
            dc = right_col - left_col
            distance = abs(dr) + abs(dc)
            orthogonal = distance == 1
            diagonal = abs(dr) == 1 and abs(dc) == 1
            coordinate_status = (
                "orthogonal" if orthogonal else "diagonal" if diagonal else "non_adjacent"
            )
            if orthogonal or diagonal:
                coordinate_verified_count += 1

            if has_coordinate_envelope and orthogonal:
                assert min_row is not None and max_row is not None
                assert min_col is not None and max_col is not None
                same_outer_row = left_row == right_row and left_row in (min_row, max_row)
                adjacent_columns = abs(left_col - right_col) == 1
                same_outer_col = left_col == right_col and left_col in (min_col, max_col)
                adjacent_rows = abs(left_row - right_row) == 1
                outer_perimeter = (same_outer_row and adjacent_columns) or (
                    same_outer_col and adjacent_rows
                )
                incident_outer = (
                    left_row in (min_row, max_row)
                    or right_row in (min_row, max_row)
                    or left_col in (min_col, max_col)
                    or right_col in (min_col, max_col)
                )

        intent = (
            edge.boundary_record_count > 0
            or edge.cross_shard_flag_count > 0
            or len(edge.shard_ids) > 1
        )
        if intent:
            declared_count += 1
        if edge.cross_shard_flag_count > 0 or len(edge.shard_ids) > 1:
            cross_shard_count += 1
        if outer_perimeter:
            outer_perimeter_count += 1
        if incident_outer:
            boundary_incident_count += 1

        raw_boundary_record_count += edge.boundary_record_count
        if edge.boundary_record_count > 0:
            duplicate_boundary_record_count += max(0, edge.boundary_record_count - 1)

        if coordinate_status == "non_adjacent":
            mismatch = {
                "type": "coordinate_adjacency_mismatch",
                "source": edge.source_id,
                "target": edge.target_id,
                "row_delta": dr,
                "col_delta": dc,
            }
            mismatches.append(mismatch)

        for source, target, label in edge.direction_labels:
            source_cell = ledger.cells.get(source)
            target_cell = ledger.cells.get(target)
            if (
                source_cell is None
                or target_cell is None
                or source_cell.row is None
                or source_cell.col is None
                or target_cell.row is None
                or target_cell.col is None
            ):
                continue
            delta_row = target_cell.row - source_cell.row
            delta_col = target_cell.col - source_cell.col
            expected = COMPASS_DIRECTIONS.get((delta_row, delta_col))
            actual = _normalize_direction(label)
            if expected is not None and actual != expected:
                direction_mismatches.append(
                    {
                        "type": "direction_label_mismatch",
                        "source": source,
                        "target": target,
                        "supplied_direction": label,
                        "coordinate_direction": expected,
                    }
                )

        if scope == "declared":
            is_boundary = intent
        elif scope == "outer_perimeter":
            is_boundary = outer_perimeter
        elif scope == "all":
            is_boundary = intent or outer_perimeter
        else:
            is_boundary = False

        check = {
            "source": edge.source_id,
            "target": edge.target_id,
            "raw_record_count": edge.raw_count,
            "boundary_record_count": edge.boundary_record_count,
            "shard_ids": sorted(edge.shard_ids, key=str),
            "coordinate_status": coordinate_status,
            "outer_perimeter": outer_perimeter,
            "incident_to_outer_perimeter": incident_outer,
            "declared_boundary_intent": intent,
            "accepted_boundary": is_boundary,
        }
        edge_checks.append(check)
        if is_boundary:
            accepted_edges.append(check)

    unresolved = sorted(
        {
            endpoint
            for edge in ledger.edges.values()
            for endpoint in (edge.source_id, edge.target_id)
            if endpoint not in ledger.cells
        },
        key=lambda value: str(value),
    )
    if unresolved:
        mismatches.append(
            {
                "type": "unresolved_endpoint",
                "endpoints": unresolved,
            }
        )

    verification_status = "passed"
    if mismatches or direction_mismatches:
        verification_status = "mismatch"

    return {
        "count": len(accepted_edges),
        "scope": scope,
        "definition": definition,
        "unique_physical_edges": len(ledger.edges),
        "declared_boundary_edge_count": declared_count,
        "cross_shard_boundary_edge_count": cross_shard_count,
        "outer_perimeter_edge_count": outer_perimeter_count,
        "boundary_incident_edge_count": boundary_incident_count,
        "coordinate_verified_edge_count": coordinate_verified_count,
        "raw_boundary_record_count": raw_boundary_record_count,
        "duplicate_boundary_record_count": duplicate_boundary_record_count,
        "duplicate_boundary_groups": sum(
            1 for edge in ledger.edges.values() if edge.boundary_record_count > 1
        ),
        "unresolved_endpoints": unresolved,
        "direction_mismatches": direction_mismatches,
        "mismatches": mismatches,
        "verification_status": verification_status,
        "boundary_edges": accepted_edges if options.include_boundary_edges else [],
        "all_edge_checks": edge_checks if options.include_boundary_edges else [],
    }
