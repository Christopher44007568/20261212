"""Compact batch kernel for the common undirected grid path.

The kernel keeps one weight and boundary state per unique physical pair. It
preserves the same verification and numerical contract as the streaming ledger.
Explicit directed relations or unequal reverse weights use the general ledger.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from .boundary import COMPASS_DIRECTIONS, DIRECTION_ALIASES, _normalize_direction
from .errors import ContractError
from .ledger import (
    BOUNDARY_KEYS,
    CELL_COL_KEYS,
    CELL_ID_KEYS,
    CELL_ROW_KEYS,
    CELL_VALUE_KEYS,
    CROSS_SHARD_KEYS,
    EDGE_SOURCE_KEYS,
    EDGE_TARGET_KEYS,
    EDGE_WEIGHT_KEYS,
    SHARD_ID_KEYS,
    Ledger,
    finite_number,
    is_boundary_record,
    is_cross_shard_record,
    optional_integer,
    pick,
    truthy_flag,
)
from .moran import compute_moran
from .options import AuditOptions
from .plain_audit import PlainBatchUnsupported, audit_plain_grid
from .significance import STATUS_ZH, analytic_moment_report, significance_report


def _fast_id_key(value: Any) -> tuple[int, float | str]:
    if isinstance(value, bool):
        return 2, str(value)
    if isinstance(value, (int, float)):
        return 0, float(value)
    return 1, str(value)


def _weight_mix(left: int, right: int, weight: float) -> int:
    return (
        (left * 1_000_003 + right * 9_176_531 + int(round(weight * 1_000_000)))
        & 0xFFFFFFFFFFFFFFFF
    )


class FastBatchEngine:
    def __init__(self, options: AuditOptions) -> None:
        self.options = options
        self.fallback_to_general = False
        self.fallback_reason: str | None = None

        self.cell_data: dict[Any, list[Any]] = {}
        self.raw_cell_records = 0
        self.duplicate_cell_records = 0
        self.shard_ids: set[str] = set()
        self.weights_identity: str | None = None
        self.shard_weight_identities: list[str] = []

        self.cell_index: dict[Any, int] = {}
        self.ordered_cell_ids: list[Any] = []
        self.rows: list[int | None] = []
        self.cols: list[int | None] = []
        self.values: list[float] = []
        self.valid_cells: list[bool] = []

        self.raw_edge_records = 0
        self.pair_weights: dict[tuple[int, int], float] = {}
        self.auto_ordered: dict[tuple[int, int], float] = {}
        self.pair_raw_counts: dict[tuple[int, int], int] = {}
        self.pair_boundary_counts: dict[tuple[int, int], int] = {}
        self.pair_cross_counts: dict[tuple[int, int], int] = {}
        self.pair_shards: dict[tuple[int, int], set[str]] = {}
        self.direction_mismatches: list[dict[str, Any]] = []
        self.unresolved_endpoints: set[Any] = set()

    def audit(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        self._collect_identity(payload)
        self._parse_cells(payload)
        self._build_cell_arrays()
        self._parse_edges(payload)

        if self.fallback_to_general:
            return None

        asymmetric = any(
            reverse in self.auto_ordered
            and self.auto_ordered[reverse] != weight
            for (source, target), weight in self.auto_ordered.items()
            for reverse in [(target, source)]
        )
        if asymmetric:
            self.fallback_to_general = True
            self.fallback_reason = "asymmetric reverse weights require directed ledger"
            return None

        self._finalize_auto_pairs()
        return self._build_report(payload)

    def _collect_identity(self, payload: dict[str, Any]) -> None:
        identity = pick(
            payload,
            (
                "weights_id",
                "weight_id",
                "weights_identity",
                "weight_identity",
                "adjacency_weight_id",
                "adjacency_weight_identity",
                "matrix_id",
                "weights_name",
            ),
        )
        weights_object = payload.get("weights")
        if identity is None and isinstance(weights_object, dict):
            identity = pick(weights_object, ("id", "weights_id", "identity", "name", "matrix_id"))
        if identity is not None:
            self.weights_identity = str(identity)

        for shard in payload.get("shards", []) or []:
            if not isinstance(shard, dict):
                self.fallback_to_general = True
                return
            shard_identity = pick(
                shard,
                (
                    "weights_id",
                    "weight_id",
                    "weights_identity",
                    "weight_identity",
                    "adjacency_weight_id",
                    "adjacency_weight_identity",
                ),
            )
            shard_id = pick(shard, SHARD_ID_KEYS)
            if shard_id is not None:
                self.shard_ids.add(str(shard_id))
            if shard_identity is not None:
                text = str(shard_identity)
                if self.weights_identity is None:
                    self.weights_identity = text
                elif text != self.weights_identity:
                    self.shard_weight_identities.append(text)

    def _iter_cell_records(self, payload: dict[str, Any]):
        for raw in payload.get("cells", []) or []:
            yield raw, None
        for shard in payload.get("shards", []) or []:
            shard_id = pick(shard, SHARD_ID_KEYS)
            shard_text = str(shard_id) if shard_id is not None else None
            for raw in shard.get("cells", []) or []:
                yield raw, shard_text

    def _parse_cells(self, payload: dict[str, Any]) -> None:
        for raw_cell, shard_id in self._iter_cell_records(payload):
            if not isinstance(raw_cell, dict):
                raise ContractError("each cell must be a JSON object")
            self.raw_cell_records += 1
            cell_id = pick(raw_cell, CELL_ID_KEYS)
            row = optional_integer(pick(raw_cell, CELL_ROW_KEYS), "cell row")
            col = optional_integer(pick(raw_cell, CELL_COL_KEYS), "cell column")
            if cell_id is None and row is not None and col is not None:
                cell_id = f"r{row}c{col}"
            if cell_id is None:
                raise ContractError("a cell requires id or both row and col")
            if shard_id is not None:
                self.shard_ids.add(shard_id)

            explicit_missing = truthy_flag(
                pick(raw_cell, ("missing", "is_missing", "isMissing"), False)
            )
            valid_flag = pick(raw_cell, ("valid", "is_valid", "observed", "is_observed"))
            if valid_flag is not None and not truthy_flag(valid_flag):
                explicit_missing = True

            value_raw = pick(raw_cell, CELL_VALUE_KEYS)
            value: float | None = None
            valid = False
            reason: str | None = None
            if explicit_missing or value_raw is None:
                reason = "explicit_missing" if explicit_missing else "absent_value"
            else:
                try:
                    value = finite_number(value_raw, f"cell {cell_id!r} value")
                except ContractError:
                    if isinstance(value_raw, float) and math.isnan(value_raw):
                        reason = "non_finite_value"
                    else:
                        raise
                else:
                    valid = True

            existing = self.cell_data.get(cell_id)
            if existing is None:
                self.cell_data[cell_id] = [row, col, value, valid, reason, 1]
                continue

            self.duplicate_cell_records += 1
            existing[5] += 1
            if row is not None:
                if existing[0] is not None and existing[0] != row:
                    raise ContractError(
                        f"cell {cell_id!r} has conflicting rows {existing[0]} and {row}"
                    )
                existing[0] = row
            if col is not None:
                if existing[1] is not None and existing[1] != col:
                    raise ContractError(
                        f"cell {cell_id!r} has conflicting columns {existing[1]} and {col}"
                    )
                existing[1] = col
            if valid:
                if existing[3] and existing[2] != value:
                    raise ContractError(
                        f"duplicate cell {cell_id!r} has conflicting values "
                        f"{existing[2]!r} and {value!r}"
                    )
                existing[2] = value
                existing[3] = True
                existing[4] = None

    def _build_cell_arrays(self) -> None:
        ordered_ids = sorted(self.cell_data, key=_fast_id_key)
        self.ordered_cell_ids = ordered_ids
        self.cell_index = {cell_id: index for index, cell_id in enumerate(ordered_ids)}
        for cell_id in ordered_ids:
            row, col, value, valid, _reason, _count = self.cell_data[cell_id]
            self.rows.append(row)
            self.cols.append(col)
            self.values.append(value if value is not None else 0.0)
            self.valid_cells.append(bool(valid))
        self.cell_data.clear()

    def _edge_lists(self, payload: dict[str, Any]):
        top_key = next(
            (
                key
                for key in ("adjacency", "edges", "links", "neighbors", "weighted_edges")
                if key in payload
            ),
            None,
        )
        if top_key is not None:
            for edge in payload.get(top_key, []) or []:
                yield edge, None
        for shard in payload.get("shards", []) or []:
            shard_id = pick(shard, SHARD_ID_KEYS)
            shard_text = str(shard_id) if shard_id is not None else None
            key = next(
                (
                    candidate
                    for candidate in ("adjacency", "edges", "links", "neighbors", "weighted_edges")
                    if candidate in shard
                ),
                None,
            )
            if key is None:
                continue
            for edge in shard.get(key, []) or []:
                yield edge, shard_text

    def _parse_edges(self, payload: dict[str, Any]) -> None:
        for raw_edge, shard_id in self._edge_lists(payload):
            if not isinstance(raw_edge, dict):
                raise ContractError("each adjacency relation must be a JSON object")
            self.raw_edge_records += 1

            if self._is_simple_canonical_edge(raw_edge):
                self._process_simple_canonical_edge(raw_edge, shard_id)
                if self.fallback_to_general:
                    return
                continue

            source = pick(raw_edge, EDGE_SOURCE_KEYS)
            target = pick(raw_edge, EDGE_TARGET_KEYS)
            if source is None or target is None:
                raise ContractError("each adjacency relation requires source and target")
            weight = finite_number(
                pick(raw_edge, EDGE_WEIGHT_KEYS, 1.0),
                f"edge {source!r}->{target!r} weight",
            )

            record_shard = pick(raw_edge, SHARD_ID_KEYS)
            effective_shard = shard_id or (
                str(record_shard) if record_shard is not None else None
            )
            if effective_shard is not None:
                self.shard_ids.add(effective_shard)

            orientation = self._orientation(raw_edge)
            if orientation == "directed":
                self.fallback_to_general = True
                self.fallback_reason = "explicit directed adjacency requires directed ledger"
                return

            source_index = self.cell_index.get(source)
            target_index = self.cell_index.get(target)
            if source_index is None or target_index is None:
                self.unresolved_endpoints.add(source)
                self.unresolved_endpoints.add(target)
                self.fallback_to_general = True
                self.fallback_reason = "unresolved adjacency endpoint"
                return

            key = (min(source_index, target_index), max(source_index, target_index))
            self.pair_raw_counts[key] = self.pair_raw_counts.get(key, 0) + 1
            if is_boundary_record(raw_edge):
                self.pair_boundary_counts[key] = (
                    self.pair_boundary_counts.get(key, 0) + 1
                )
            if is_cross_shard_record(raw_edge):
                self.pair_cross_counts[key] = self.pair_cross_counts.get(key, 0) + 1
            if effective_shard is not None:
                self.pair_shards.setdefault(key, set()).add(effective_shard)

            self._check_direction_label(raw_edge, source, target, source_index, target_index)

            if orientation == "undirected":
                self._merge_pair_weight(key, weight)
            else:
                ordered_key = (source_index, target_index)
                existing_ordered = self.auto_ordered.get(ordered_key)
                if existing_ordered is not None and existing_ordered != weight:
                    raise ContractError(
                        f"conflicting weights for relation {source!r}->{target!r}"
                    )
                self.auto_ordered[ordered_key] = weight

    @staticmethod
    def _orientation(record: dict[str, Any]) -> str | None:
        # Local import keeps the alias normalization in one tested implementation.
        from .ledger import normalize_orientation

        return normalize_orientation(record)

    @staticmethod
    def _is_simple_canonical_edge(record: dict[str, Any]) -> bool:
        keys = record.keys()
        if not {"source", "target"}.issubset(keys):
            return False
        if not keys <= {"source", "target", "weight"}:
            return False
        weight = record.get("weight", 1.0)
        return (
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(float(weight))
        )

    def _process_simple_canonical_edge(
        self,
        raw_edge: dict[str, Any],
        shard_id: str | None,
    ) -> None:
        source = raw_edge["source"]
        target = raw_edge["target"]
        weight = float(raw_edge.get("weight", 1.0))
        if shard_id is not None:
            self.shard_ids.add(shard_id)

        source_index = self.cell_index.get(source)
        target_index = self.cell_index.get(target)
        if source_index is None or target_index is None:
            self.unresolved_endpoints.add(source)
            self.unresolved_endpoints.add(target)
            self.fallback_to_general = True
            self.fallback_reason = "unresolved adjacency endpoint"
            return

        key = (min(source_index, target_index), max(source_index, target_index))
        self.pair_raw_counts[key] = self.pair_raw_counts.get(key, 0) + 1
        existing = self.pair_weights.get(key)
        if existing is not None and existing != weight:
            self.fallback_to_general = True
            self.fallback_reason = "conflicting simple pair weights require directed ledger"
            return
        self._merge_pair_weight(key, weight)

    def _merge_pair_weight(self, key: tuple[int, int], weight: float) -> None:
        existing = self.pair_weights.get(key)
        if existing is not None and existing != weight:
            raise ContractError(f"conflicting merged weights for pair {key}: {existing} and {weight}")
        self.pair_weights[key] = weight

    def _check_direction_label(
        self,
        raw_edge: dict[str, Any],
        source: Any,
        target: Any,
        source_index: int,
        target_index: int,
    ) -> None:
        label = pick(raw_edge, ("direction_label", "directionCode", "bearing", "compass"))
        if label is None:
            direction = pick(raw_edge, ("direction", "dir"))
            if direction is not None:
                text = str(direction).strip().lower().replace(" ", "_")
                if text not in {
                    "directed", "one_way", "forward", "direct", "d",
                    "undirected", "symmetric", "two_way", "both", "u",
                }:
                    label = direction
        if label is None:
            return
        source_row = self.rows[source_index]
        source_col = self.cols[source_index]
        target_row = self.rows[target_index]
        target_col = self.cols[target_index]
        if None in (source_row, source_col, target_row, target_col):
            return
        delta_row = target_row - source_row
        delta_col = target_col - source_col
        expected = COMPASS_DIRECTIONS.get((delta_row, delta_col))
        actual = _normalize_direction(str(label))
        if expected is not None and actual != expected:
            self.direction_mismatches.append(
                {
                    "type": "direction_label_mismatch",
                    "source": source,
                    "target": target,
                    "supplied_direction": label,
                    "coordinate_direction": expected,
                }
            )

    def _finalize_auto_pairs(self) -> None:
        for (source, target), weight in self.auto_ordered.items():
            key = (min(source, target), max(source, target))
            self._merge_pair_weight(key, weight)

    def _coordinate_envelope(self) -> tuple[int | None, int | None, int | None, int | None]:
        rows = [row for row in self.rows if row is not None]
        cols = [col for col in self.cols if col is not None]
        if not rows or not cols:
            return None, None, None, None
        return min(rows), max(rows), min(cols), max(cols)

    def _boundary_audit(self, options: AuditOptions) -> dict[str, Any]:
        min_row, max_row, min_col, max_col = self._coordinate_envelope()
        has_envelope = all(value is not None for value in (min_row, max_row, min_col, max_col))

        has_intent = bool(
            self.pair_boundary_counts
            or self.pair_cross_counts
            or any(len(shards) > 1 for shards in self.pair_shards.values())
        )
        scope = options.boundary_scope
        if scope == "auto":
            scope = "declared" if has_intent else "outer_perimeter"
        definitions = {
            "declared": "unique edge carrying a boundary, cross-shard, or repeated-shard assertion",
            "outer_perimeter": "unique axis-adjacent edge lying on the coordinate-grid outer perimeter",
            "all": "union of declared boundary intent and coordinate outer-perimeter edges",
        }

        accepted: list[dict[str, Any]] = []
        all_checks: list[dict[str, Any]] = []
        mismatches: list[dict[str, Any]] = []
        declared_count = cross_count = outer_count = incident_count = coord_verified = 0
        accepted_count = 0
        raw_boundary_records = sum(self.pair_boundary_counts.values())
        duplicate_boundary_records = sum(
            max(0, count - 1) for count in self.pair_boundary_counts.values()
        )

        ordered_keys = (
            sorted(self.pair_weights) if options.include_boundary_edges else self.pair_weights.keys()
        )
        for key in ordered_keys:
            left, right = key
            left_row, left_col = self.rows[left], self.cols[left]
            right_row, right_col = self.rows[right], self.cols[right]
            coordinate_status = "missing_coordinates"
            orthogonal = False
            outer = False
            incident_outer = False
            dr = dc = None
            if (
                left_row is not None
                and left_col is not None
                and right_row is not None
                and right_col is not None
            ):
                assert left_row is not None and left_col is not None
                assert right_row is not None and right_col is not None
                dr = right_row - left_row
                dc = right_col - left_col
                distance = abs(dr) + abs(dc)
                orthogonal = distance == 1
                diagonal = abs(dr) == 1 and abs(dc) == 1
                coordinate_status = "orthogonal" if orthogonal else "diagonal" if diagonal else "non_adjacent"
                if orthogonal or diagonal:
                    coord_verified += 1
                if coordinate_status == "non_adjacent":
                    mismatches.append(
                        {
                            "type": "coordinate_adjacency_mismatch",
                            "source": self._cell_label(left),
                            "target": self._cell_label(right),
                            "row_delta": dr,
                            "col_delta": dc,
                        }
                    )
                if has_envelope and orthogonal:
                    assert min_row is not None and max_row is not None
                    assert min_col is not None and max_col is not None
                    same_outer_row = left_row == right_row and left_row in (min_row, max_row)
                    same_outer_col = left_col == right_col and left_col in (min_col, max_col)
                    outer = (
                        (same_outer_row and abs(left_col - right_col) == 1)
                        or (same_outer_col and abs(left_row - right_row) == 1)
                    )
                    incident_outer = (
                        left_row in (min_row, max_row)
                        or right_row in (min_row, max_row)
                        or left_col in (min_col, max_col)
                        or right_col in (min_col, max_col)
                    )

            boundary_count = self.pair_boundary_counts.get(key, 0)
            cross_flag_count = self.pair_cross_counts.get(key, 0)
            shards = self.pair_shards.get(key, set())
            intent = boundary_count > 0 or cross_flag_count > 0 or len(shards) > 1
            if intent:
                declared_count += 1
            if cross_flag_count > 0 or len(shards) > 1:
                cross_count += 1
            if outer:
                outer_count += 1
            if incident_outer:
                incident_count += 1

            if scope == "declared":
                is_boundary = intent
            elif scope == "outer_perimeter":
                is_boundary = outer
            elif scope == "all":
                is_boundary = intent or outer
            else:
                is_boundary = False

            if options.include_boundary_edges:
                check = {
                    "source": self._cell_label(left),
                    "target": self._cell_label(right),
                    "raw_record_count": self._pair_raw_count(key),
                    "boundary_record_count": boundary_count,
                    "shard_ids": sorted(shards, key=str),
                    "coordinate_status": coordinate_status,
                    "outer_perimeter": outer,
                    "incident_to_outer_perimeter": incident_outer,
                    "declared_boundary_intent": intent,
                    "accepted_boundary": is_boundary,
                }
                all_checks.append(check)
            if is_boundary:
                accepted_count += 1
                if options.include_boundary_edges:
                    accepted.append(check)

        unresolved = sorted(self.unresolved_endpoints, key=lambda value: str(value))
        if unresolved:
            mismatches.append({"type": "unresolved_endpoint", "endpoints": unresolved})
        verification_status = (
            "mismatch" if mismatches or self.direction_mismatches else "passed"
        )
        return {
            "count": accepted_count,
            "scope": scope,
            "definition": definitions[scope],
            "unique_physical_edges": len(self.pair_weights),
            "declared_boundary_edge_count": declared_count,
            "cross_shard_boundary_edge_count": cross_count,
            "outer_perimeter_edge_count": outer_count,
            "boundary_incident_edge_count": incident_count,
            "coordinate_verified_edge_count": coord_verified,
            "raw_boundary_record_count": raw_boundary_records,
            "duplicate_boundary_record_count": duplicate_boundary_records,
            "duplicate_boundary_groups": sum(
                count > 1 for count in self.pair_boundary_counts.values()
            ),
            "unresolved_endpoints": unresolved,
            "direction_mismatches": self.direction_mismatches,
            "mismatches": mismatches,
            "verification_status": verification_status,
            "boundary_edges": accepted if options.include_boundary_edges else [],
            "all_edge_checks": all_checks if options.include_boundary_edges else [],
        }

    def _cell_label(self, index: int) -> Any:
        return self.ordered_cell_ids[index] if index < len(self.ordered_cell_ids) else index

    def _pair_raw_count(self, key: tuple[int, int]) -> int:
        return self.pair_raw_counts.get(key, 1)

    def _moran_and_significance(
        self, options: AuditOptions
    ) -> tuple[float | None, dict[str, Any], str, list[str]]:
        valid_positions = [index for index, valid in enumerate(self.valid_cells) if valid]
        n_valid = len(valid_positions)
        warnings: list[str] = []
        if n_valid == 0:
            return None, self._degenerate("missing_only", "every supplied cell is missing or non-finite"), "missing_only", warnings

        valid_values = [self.values[index] for index in valid_positions]
        mean = math.fsum(valid_values) / n_valid
        if n_valid == 1:
            return (
                None,
                self._degenerate("single_cell", "Moran's I needs at least two valid cells"),
                "single_cell",
                warnings,
            )
        centered = [0.0] * len(self.values)
        for index in valid_positions:
            centered[index] = self.values[index] - mean
        denominator = math.fsum(centered[index] ** 2 for index in valid_positions)
        if denominator == 0.0:
            return None, self._degenerate(
                "constant_values", "valid values have zero centered sum of squares"
            ), "constant_values", warnings

        included_pairs = [
            key
            for key, weight in self.pair_weights.items()
            if key[0] != key[1] and self.valid_cells[key[0]] and self.valid_cells[key[1]]
        ]
        excluded_missing_entries = sum(
            2
            for key in self.pair_weights
            if key[0] != key[1]
            and not (self.valid_cells[key[0]] and self.valid_cells[key[1]])
        )
        self_loop_count = sum(key[0] == key[1] for key in self.pair_weights)
        if excluded_missing_entries:
            warnings.append(
                f"{excluded_missing_entries} symmetric weight entries touch missing or invalid cells and were excluded from Moran's I"
            )
        if self_loop_count:
            warnings.append(f"{self_loop_count} self-loop physical pairs were excluded")

        pair_weight_sum = math.fsum(self.pair_weights[key] for key in included_pairs)
        if pair_weight_sum == 0.0:
            return None, self._degenerate(
                "no_valid_adjacency", "adjacency weight sum is zero"
            ), "no_valid_adjacency", warnings

        numerator = math.fsum(
            2.0
            * self.pair_weights[key]
            * centered[key[0]]
            * centered[key[1]]
            for key in included_pairs
        )
        moran_i = n_valid * numerator / (2.0 * pair_weight_sum * denominator)

        if options.significance_method in {"auto", "exact_permutation"} and (
            n_valid <= options.exact_permutation_limit
        ):
            compact_index = {cell_index: position for position, cell_index in enumerate(valid_positions)}
            weights: dict[tuple[int, int], float] = {}
            for left, right in included_pairs:
                a = compact_index[left]
                b = compact_index[right]
                weight = self.pair_weights[(left, right)]
                weights[(a, b)] = weight
                weights[(b, a)] = weight
            significance = significance_report(valid_values, weights, moran_i, options)
        else:
            degrees = [0.0] * len(self.values)
            s1_terms = []
            for key in included_pairs:
                weight = self.pair_weights[key]
                left, right = key
                degrees[left] += weight
                degrees[right] += weight
                s1_terms.append(4.0 * weight * weight)
            s0 = 2.0 * pair_weight_sum
            s1 = math.fsum(s1_terms)
            s2 = 4.0 * math.fsum(degrees[index] ** 2 for index in valid_positions)
            fourth_sum = math.fsum(centered[index] ** 4 for index in valid_positions)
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

        status = str(significance["status_code"])
        moran_dict = {
            "value": moran_i,
            "n": n_valid,
            "mean": mean,
            "centered_sum_of_squares": denominator,
            "weighted_cross_product": numerator,
            "weight_sum_s0": 2.0 * pair_weight_sum,
            "used_weight_entries": 2 * len(included_pairs),
            "formula": "n / S0 * sum(w_ij z_i z_j) / sum(z_i^2)",
            "reason": None,
        }
        return moran_i, {**significance, "_moran": moran_dict}, status, warnings

    @staticmethod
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

    def _fingerprint(self) -> str:
        mixed = 0
        for (left, right), weight in self.pair_weights.items():
            mixed ^= _weight_mix(left, right, weight)
        return f"{mixed:016x}"

    def _build_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        boundary = self._boundary_audit(self.options)
        moran_i, significance, status_code, moran_warnings = self._moran_and_significance(
            self.options
        )
        moran_dict = significance.pop("_moran") if "_moran" in significance else None

        if not self.cell_data and not self.cell_index:
            status_code = "empty_grid"
            significance = self._degenerate("empty_grid", "no cell records were supplied")
        elif moran_i is None and status_code not in {
            "empty_grid",
            "missing_only",
            "single_cell",
            "constant_values",
            "no_valid_adjacency",
        }:
            status_code = "no_valid_adjacency"

        fingerprint = self._fingerprint()
        weight_identity = self.weights_identity or f"weight-matrix-{fingerprint}"
        warnings = list(moran_warnings)
        if self.shard_weight_identities:
            warnings.append(
                "multiple adjacency weight identities were seen: "
                + ", ".join(sorted(set(self.shard_weight_identities)))
            )
        if self.duplicate_cell_records:
            warnings.append(
                f"{self.duplicate_cell_records} duplicate cell records were merged by cell identity"
            )
        duplicate_physical_records = max(
            0, self.raw_edge_records - len(self.pair_weights)
        )
        if duplicate_physical_records:
            warnings.append(
                f"{duplicate_physical_records} repeated physical adjacency records were deduplicated"
            )
        if boundary["verification_status"] == "mismatch":
            warnings.append("boundary or direction verification found contradictions")
        if boundary["unresolved_endpoints"]:
            warnings.append("some adjacency endpoints have no matching cell record")

        audit_status = "completed"
        if warnings:
            audit_status = "completed_with_warnings"
        if self.options.strict and boundary["verification_status"] == "mismatch":
            audit_status = "verification_failed"

        counts = {
            "cell_records": len(self.cell_index),
            "raw_cell_records": self.raw_cell_records,
            "duplicate_cell_records": self.duplicate_cell_records,
            "valid_cells": sum(self.valid_cells),
            "missing_cells": sum(not valid for valid in self.valid_cells),
            "raw_edge_records": self.raw_edge_records,
            "unique_physical_edges": len(self.pair_weights),
            "unique_weight_entries": 2 * len(self.pair_weights),
            "exact_duplicate_edge_records": duplicate_physical_records,
            "shard_count": len(self.shard_ids),
            "unresolved_endpoint_count": len(self.unresolved_endpoints),
            "weight_entries_without_valid_endpoint": 0,
            "self_loop_weight_entries": sum(key[0] == key[1] for key in self.pair_weights),
            "used_valid_weight_entries": int(moran_dict["used_weight_entries"]) if moran_dict else 0,
            "excluded_missing_endpoint_entries": sum(
                2
                for key in self.pair_weights
                if key[0] != key[1]
                and not (self.valid_cells[key[0]] and self.valid_cells[key[1]])
            ),
        }

        weight_report: dict[str, Any] = {
            "identity": weight_identity,
            "supplied_identity": self.weights_identity,
            "fingerprint": fingerprint,
            "convention": "compact symmetric physical-pair kernel; explicit directed paths use the general ledger",
            "directed_entries_after_merge": counts["unique_weight_entries"],
            "weight_sum_s0": 2.0 * math.fsum(self.pair_weights.values()),
        }
        if self.options.include_weight_entries:
            labels = {position: cell_id for cell_id, position in self.cell_index.items()}
            weight_report["entries"] = [
                {"source": labels[left], "target": labels[right], "weight": weight}
                for (left, right), weight in sorted(
                    self.pair_weights.items(), key=lambda item: item[0]
                )
            ]

        return {
            "schema_version": "spatial-audit/1.0",
            "audit_status": audit_status,
            "morans_i": moran_i,
            "自相关值": moran_i,
            "adjacency_weight_identity": weight_identity,
            "邻接权重身份": weight_identity,
            "boundary_edge_count": int(boundary["count"]),
            "边界边数": int(boundary["count"]),
            "valid_cell_count": counts["valid_cells"],
            "有效格数": counts["valid_cells"],
            "significance_status": status_code,
            "显著性状态": STATUS_ZH[status_code],
            "significance_status_zh": STATUS_ZH[status_code],
            "status_reason": significance.get("reason"),
            "counts": counts,
            "adjacency_weights": weight_report,
            "boundary": boundary,
            "moran": moran_dict
            or {
                "value": None,
                "n": counts["valid_cells"],
                "reason": {
                    "empty_grid": "empty_valid_grid",
                    "missing_only": "all_cells_missing_or_invalid",
                    "single_cell": "single_valid_cell",
                    "constant_values": "constant_values_have_zero_variance",
                    "no_valid_adjacency": significance.get("reason"),
                }.get(status_code, significance.get("reason")),
            },
            "significance": significance,
            "data_quality": {
                "warnings": warnings,
                "boundary_verification_status": boundary["verification_status"],
                "fast_kernel": True,
            },
            "options": {
                "alpha": self.options.alpha,
                "significance_method": self.options.significance_method,
                "boundary_scope": self.options.boundary_scope,
                "seed": self.options.seed,
            },
        }


def audit_payload_fast(payload: dict[str, Any], options: AuditOptions) -> dict[str, Any]:
    uses_plain_shape = (
        not options.include_boundary_edges
        and not options.include_weight_entries
        and options.boundary_scope == "auto"
        and isinstance(payload, dict)
        and not any(key in payload for key in ("shards", "batches", "parts", "fragments"))
        and isinstance(payload.get("cells"), list)
        and isinstance(payload.get("adjacency"), list)
    )
    if uses_plain_shape:
        try:
            return audit_plain_grid(payload, options)
        except PlainBatchUnsupported:
            pass
    engine = FastBatchEngine(options)
    report = engine.audit(payload)
    if report is not None:
        return report
    from .audit import build_report

    ledger = Ledger(options)
    ledger.add_payload(payload)
    return build_report(ledger, options)
