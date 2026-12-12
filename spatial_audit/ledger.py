"""Deterministic cell and adjacency ledgers.

The ledger keeps unique cell identities and unique weight relations. Raw shard
records are counted for diagnostics but are not retained as growing history.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .errors import ContractError
from .options import AuditOptions


CELL_ID_KEYS = ("id", "cell_id", "cellId", "cell", "key", "name")
CELL_ROW_KEYS = ("row", "row_index", "r", "y")
CELL_COL_KEYS = ("col", "column", "col_index", "c", "x")
CELL_VALUE_KEYS = ("value", "v", "z", "metric", "observation", "score", "data")
EDGE_SOURCE_KEYS = ("source", "src", "from", "origin", "a", "i", "source_id")
EDGE_TARGET_KEYS = ("target", "dst", "to", "destination", "b", "j", "target_id")
EDGE_WEIGHT_KEYS = ("weight", "w", "strength", "coefficient", "coef", "value")
SHARD_ID_KEYS = ("shard_id", "shardId", "shard", "partition_id", "partition", "batch_id")

DIRECTED_WORDS = {
    "directed",
    "one-way",
    "one_way",
    "forward",
    "direct",
    "d",
    "有向",
    "单向",
}
UNDIRECTED_WORDS = {
    "undirected",
    "symmetric",
    "symmetrical",
    "two-way",
    "two_way",
    "both",
    "u",
    "无向",
    "双向",
}
BOUNDARY_KEYS = (
    "boundary",
    "is_boundary",
    "isBoundary",
    "boundary_edge",
    "boundaryEdge",
    "on_boundary",
    "onBoundary",
    "is_boundary_edge",
    "isBoundaryEdge",
)
CROSS_SHARD_KEYS = (
    "cross_shard",
    "crossShard",
    "cross_partition",
    "crossPartition",
    "cross_boundary",
    "crossBoundary",
)


def pick(record: dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


def identity_sort_key(value: Any) -> tuple[str, str]:
    if isinstance(value, bool):
        kind = "bool"
    elif isinstance(value, (int, float)):
        kind = "number"
    elif isinstance(value, str):
        kind = "str"
    else:
        kind = type(value).__name__
    return kind, str(value)


def finite_number(value: Any, description: str) -> float:
    if isinstance(value, bool):
        raise ContractError(f"{description} must be numeric, got boolean")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ContractError(f"{description} must be finite")
        return number
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError as exc:
            raise ContractError(f"{description} is not numeric: {value!r}") from exc
        if math.isfinite(number):
            return number
    raise ContractError(f"{description} must be numeric, got {type(value).__name__}")


def optional_integer(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ContractError(f"{field_name} must be an integer coordinate")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                number = float(value)
            except ValueError as exc:
                raise ContractError(f"{field_name} is not an integer") from exc
            if number.is_integer():
                return int(number)
    raise ContractError(f"{field_name} must be an integer coordinate, got {value!r}")


def truthy_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "boundary", "outer"}
    return bool(value)


def normalize_orientation(record: dict[str, Any]) -> str | None:
    orientation = pick(
        record,
        ("orientation", "orientation_type", "weight_orientation", "directedness"),
    )
    if orientation is not None:
        text = str(orientation).strip().lower().replace(" ", "_")
        if text in DIRECTED_WORDS:
            return "directed"
        if text in UNDIRECTED_WORDS:
            return "undirected"
        raise ContractError(f"unsupported adjacency orientation: {orientation!r}")

    directed = pick(record, ("directed", "is_directed", "isDirected"))
    if directed is not None:
        return "directed" if truthy_flag(directed) else "undirected"

    symmetric = pick(record, ("symmetric", "is_symmetric", "isSymmetric"))
    if symmetric is not None:
        return "undirected" if truthy_flag(symmetric) else "directed"

    direction = pick(record, ("direction", "dir"))
    if direction is not None and str(direction).strip().lower().replace(" ", "_") in (
        DIRECTED_WORDS | UNDIRECTED_WORDS
    ):
        text = str(direction).strip().lower().replace(" ", "_")
        return "directed" if text in DIRECTED_WORDS else "undirected"
    return None


def is_boundary_record(record: dict[str, Any]) -> bool:
    if any(truthy_flag(record[key]) for key in BOUNDARY_KEYS if key in record):
        return True
    kind = record.get("kind") or record.get("edge_type") or record.get("type")
    return isinstance(kind, str) and "boundary" in kind.lower()


def is_cross_shard_record(record: dict[str, Any]) -> bool:
    return any(truthy_flag(record[key]) for key in CROSS_SHARD_KEYS if key in record)


@dataclass
class CellState:
    cell_id: Any
    row: int | None
    col: int | None
    value: float | None
    valid: bool
    missing_reason: str | None
    shard_ids: set[str] = field(default_factory=set)
    raw_count: int = 1


@dataclass
class EdgeState:
    pair_key: tuple[Any, Any]
    source_id: Any
    target_id: Any
    raw_count: int = 0
    boundary_record_count: int = 0
    cross_shard_flag_count: int = 0
    shard_ids: set[str] = field(default_factory=set)
    boundary_examples: list[dict[str, Any]] = field(default_factory=list)
    direction_labels: list[tuple[Any, Any, str]] = field(default_factory=list)
    explicit_entries: dict[tuple[Any, Any], float] = field(default_factory=dict)
    auto_entries: dict[tuple[Any, Any], float] = field(default_factory=dict)


class Ledger:
    """Merge all shard records into canonical cell and edge state."""

    def __init__(self, options: AuditOptions | None = None) -> None:
        self.options = options or AuditOptions()
        self.cells: dict[Any, CellState] = {}
        self.edges: dict[tuple[Any, Any], EdgeState] = {}
        self.weight_entries: dict[tuple[Any, Any], float] = {}
        self.shard_ids: set[str] = set()
        self.weights_identity: str | None = None
        self.shard_weight_identities: list[str] = []
        self.raw_cell_records = 0
        self.raw_edge_records = 0
        self.duplicate_cell_records = 0
        self.exact_duplicate_edge_records = 0
        self._seen_raw_edge_identities: set[tuple[Any, Any, float, str]] = set()

    def add_payload(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            raise ContractError("audit payload must be a JSON object")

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
            identity = pick(
                weights_object,
                ("id", "weights_id", "identity", "name", "matrix_id"),
            )
        if identity is not None:
            identity_text = str(identity)
            if self.weights_identity is None:
                self.weights_identity = identity_text
            elif identity_text != self.weights_identity:
                self.shard_weight_identities.append(identity_text)

        for cell in payload.get("cells", []) or []:
            self.add_cell(cell)
        for edge in self._edge_records(payload):
            self.add_edge(edge)

        shards = payload.get("shards")
        if shards is None:
            shards = payload.get("batches") or payload.get("parts") or payload.get("fragments")
        if shards is not None:
            if not isinstance(shards, list):
                raise ContractError("shards must be a list of payload objects")
            for shard in shards:
                self.add_shard(shard)

    @staticmethod
    def _edge_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
        for key in ("adjacency", "edges", "links", "neighbors", "weighted_edges"):
            value = payload.get(key)
            if value is not None:
                if not isinstance(value, list):
                    raise ContractError(f"{key} must be a list")
                return value
        return []

    def add_shard(self, shard: dict[str, Any]) -> None:
        if not isinstance(shard, dict):
            raise ContractError("each shard must be a JSON object")
        shard_id = pick(shard, SHARD_ID_KEYS)
        shard_id_text = str(shard_id) if shard_id is not None else None
        if shard_id_text is not None:
            self.shard_ids.add(shard_id_text)

        identity = pick(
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
        if identity is not None:
            identity_text = str(identity)
            if self.weights_identity is None:
                self.weights_identity = identity_text
            elif identity_text != self.weights_identity:
                self.shard_weight_identities.append(identity_text)

        for cell in shard.get("cells", []) or []:
            self.add_cell(cell, shard_id_text)
        for edge in self._edge_records(shard):
            self.add_edge(edge, shard_id_text)

    def add_cell(self, raw_cell: Any, shard_id: str | None = None) -> CellState:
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

        record_shard = pick(raw_cell, SHARD_ID_KEYS)
        effective_shard = shard_id or (str(record_shard) if record_shard is not None else None)
        if effective_shard is not None:
            self.shard_ids.add(effective_shard)

        explicit_missing = truthy_flag(
            pick(raw_cell, ("missing", "is_missing", "isMissing"), False)
        )
        valid_flag = pick(raw_cell, ("valid", "is_valid", "observed", "is_observed"))
        if valid_flag is not None and not truthy_flag(valid_flag):
            explicit_missing = True

        value_raw = pick(raw_cell, CELL_VALUE_KEYS)
        value: float | None = None
        valid = False
        missing_reason: str | None = None
        if explicit_missing or value_raw is None:
            missing_reason = "explicit_missing" if explicit_missing else "absent_value"
        else:
            try:
                value = finite_number(value_raw, f"cell {cell_id!r} value")
            except ContractError as exc:
                if isinstance(value_raw, float) and math.isnan(value_raw):
                    missing_reason = "non_finite_value"
                else:
                    raise
            else:
                valid = True

        existing = self.cells.get(cell_id)
        if existing is None:
            state = CellState(
                cell_id=cell_id,
                row=row,
                col=col,
                value=value,
                valid=valid,
                missing_reason=missing_reason,
            )
            if effective_shard is not None:
                state.shard_ids.add(effective_shard)
            self.cells[cell_id] = state
            return state

        self.duplicate_cell_records += 1
        existing.raw_count += 1
        if effective_shard is not None:
            existing.shard_ids.add(effective_shard)
        if row is not None:
            if existing.row is not None and existing.row != row:
                raise ContractError(
                    f"cell {cell_id!r} has conflicting rows {existing.row} and {row}"
                )
            existing.row = row
        if col is not None:
            if existing.col is not None and existing.col != col:
                raise ContractError(
                    f"cell {cell_id!r} has conflicting columns {existing.col} and {col}"
                )
            existing.col = col
        if valid:
            if existing.valid and existing.value != value:
                raise ContractError(
                    f"duplicate cell {cell_id!r} has conflicting values "
                    f"{existing.value!r} and {value!r}"
                )
            existing.value = value
            existing.valid = True
            existing.missing_reason = None
        return existing

    def add_edge(self, raw_edge: Any, shard_id: str | None = None) -> EdgeState:
        if not isinstance(raw_edge, dict):
            raise ContractError("each adjacency relation must be a JSON object")
        self.raw_edge_records += 1

        source = pick(raw_edge, EDGE_SOURCE_KEYS)
        target = pick(raw_edge, EDGE_TARGET_KEYS)
        if source is None or target is None:
            raise ContractError("each adjacency relation requires source and target")

        weight_raw = pick(raw_edge, EDGE_WEIGHT_KEYS, 1.0)
        weight = finite_number(weight_raw, f"edge {source!r}->{target!r} weight")

        record_shard = pick(raw_edge, SHARD_ID_KEYS)
        effective_shard = shard_id or (str(record_shard) if record_shard is not None else None)
        if effective_shard is not None:
            self.shard_ids.add(effective_shard)

        orientation = normalize_orientation(raw_edge)
        boundary = is_boundary_record(raw_edge)
        cross_shard = is_cross_shard_record(raw_edge)
        direction_label = pick(raw_edge, ("direction_label", "directionCode", "bearing", "compass"))
        if direction_label is None:
            direction = pick(raw_edge, ("direction", "dir"))
            if direction is not None and orientation is None:
                direction_text = str(direction).strip().lower().replace(" ", "_")
                if direction_text not in DIRECTED_WORDS | UNDIRECTED_WORDS:
                    direction_label = direction

        raw_identity = (source, target, weight, orientation or "auto")
        if raw_identity in self._seen_raw_edge_identities:
            self.exact_duplicate_edge_records += 1
        else:
            self._seen_raw_edge_identities.add(raw_identity)

        left, right = sorted((source, target), key=identity_sort_key)
        pair_key = (left, right)
        edge = self.edges.get(pair_key)
        if edge is None:
            edge = EdgeState(pair_key=pair_key, source_id=left, target_id=right)
            self.edges[pair_key] = edge

        edge.raw_count += 1
        if effective_shard is not None:
            edge.shard_ids.add(effective_shard)
        if boundary:
            edge.boundary_record_count += 1
            if len(edge.boundary_examples) < 8:
                edge.boundary_examples.append(
                    {
                        "source": source,
                        "target": target,
                        "weight": weight,
                        "shard_id": effective_shard,
                    }
                )
        if cross_shard:
            edge.cross_shard_flag_count += 1
        if direction_label is not None:
            edge.direction_labels.append((source, target, str(direction_label)))

        if orientation == "directed":
            self._add_weight_entry(edge.explicit_entries, (source, target), weight)
        elif orientation == "undirected":
            self._add_weight_entry(edge.explicit_entries, (source, target), weight)
            self._add_weight_entry(edge.explicit_entries, (target, source), weight)
        else:
            self._add_weight_entry(edge.auto_entries, (source, target), weight)
        return edge

    @staticmethod
    def _add_weight_entry(
        entries: dict[tuple[Any, Any], float],
        key: tuple[Any, Any],
        weight: float,
    ) -> None:
        existing = entries.get(key)
        if existing is not None and existing != weight:
            raise ContractError(
                f"conflicting weights for relation {key[0]!r}->{key[1]!r}: "
                f"{existing!r} and {weight!r}"
            )
        entries[key] = weight

    def finalize_weight_entries(self) -> dict[tuple[Any, Any], float]:
        """Resolve auto orientation and return canonical directed W entries."""
        entries: dict[tuple[Any, Any], float] = {}

        def add(key: tuple[Any, Any], weight: float) -> None:
            existing = entries.get(key)
            if existing is not None and existing != weight:
                raise ContractError(
                    f"conflicting merged weights for {key[0]!r}->{key[1]!r}: "
                    f"{existing!r} and {weight!r}"
                )
            entries[key] = weight

        for edge in self.edges.values():
            for key, weight in edge.explicit_entries.items():
                add(key, weight)

            auto = edge.auto_entries
            for key, weight in auto.items():
                add(key, weight)
            for (source, target), weight in list(auto.items()):
                if (target, source) not in auto:
                    add((target, source), weight)

        self.weight_entries = entries
        return entries

    def canonical_cells(self) -> list[CellState]:
        return sorted(self.cells.values(), key=lambda cell: identity_sort_key(cell.cell_id))

    def counts(self, valid_index: dict[Any, int]) -> dict[str, int]:
        unresolved = {
            endpoint
            for edge in self.edges.values()
            for endpoint in (edge.source_id, edge.target_id)
            if endpoint not in self.cells
        }
        missing_endpoint_entries = 0
        self_loop_entries = 0
        for source, target in self.weight_entries:
            if source not in valid_index or target not in valid_index:
                missing_endpoint_entries += 1
            if source == target:
                self_loop_entries += 1

        return {
            "cell_records": len(self.cells),
            "raw_cell_records": self.raw_cell_records,
            "duplicate_cell_records": self.duplicate_cell_records,
            "valid_cells": sum(cell.valid for cell in self.cells.values()),
            "missing_cells": sum(not cell.valid for cell in self.cells.values()),
            "raw_edge_records": self.raw_edge_records,
            "unique_physical_edges": len(self.edges),
            "unique_weight_entries": len(self.weight_entries),
            "exact_duplicate_edge_records": self.exact_duplicate_edge_records,
            "shard_count": len(self.shard_ids),
            "unresolved_endpoint_count": len(unresolved),
            "weight_entries_without_valid_endpoint": missing_endpoint_entries,
            "self_loop_weight_entries": self_loop_entries,
        }
