"""Deterministic single-linkage clustering with exact tie handling.

The hierarchy uses the canonical Kruskal order

``(height, lower leaf key, upper leaf key)``.

Every leaf and every undirected pair therefore has a total identity.  Shard
arrival order, duplicate records, and node position in the input cannot change
the resulting merges.  Distances are retained once per undirected pair.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
import hashlib
import json
import math
import struct
from typing import Any

from .errors import (
    ConflictingDistanceError,
    EmptyInputError,
    InvalidDistanceError,
    InvalidLeafError,
    SnapshotError,
)
from .model import (
    SCHEMA_VERSION,
    Hierarchy,
    Leaf,
    Merge,
    TieGroup,
    canonical_json,
    cluster_identity,
    digest_text,
    height_bits,
)


_SNAPSHOT_VERSION = "stable-hac-snapshot/1"


def _leaf_sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, int):
        return (2, Decimal(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidLeafError("leaf ids must be finite numbers")
        return (2, Decimal(str(value)))
    if isinstance(value, str):
        return (3, value)
    if isinstance(value, bytes):
        return (4, value.hex())
    if isinstance(value, (list, tuple, dict)):
        try:
            text = canonical_json(value)
        except (TypeError, ValueError) as exc:
            raise InvalidLeafError("leaf ids must be JSON encodable") from exc
        return (4, text)
    raise InvalidLeafError(
        "leaf ids must be None, bool, int, finite float, str, bytes, or JSON values"
    )


def _leaf_key(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool:" + ("1" if value else "0")
    if isinstance(value, int):
        return "int:" + str(value)
    if isinstance(value, float):
        return "float:" + struct.pack("<d", 0.0 if value == 0.0 else value).hex()
    if isinstance(value, str):
        return "str:" + value
    if isinstance(value, bytes):
        return "bytes:" + value.hex()
    return "json:" + canonical_json(value)


def _canonical_height(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidDistanceError("distance must be a real number")
    height = float(value)
    if not math.isfinite(height):
        raise InvalidDistanceError("distance must be finite")
    return 0.0 if height == 0.0 else height


def _edge_identity(keys: Sequence[str]) -> str:
    return "e_" + digest_text(keys)[:24]


_MASK64 = (1 << 64) - 1


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _rotl64(value: int, amount: int) -> int:
    return ((value << amount) | (value >> (64 - amount))) & _MASK64


def _fold_edges(
    records: Iterable[tuple[int, int, float]],
) -> tuple[int, int, int, int, int]:
    count = 0
    sum1 = sum2 = xor1 = xor2 = 0
    for left, right, height in records:
        if left > right:
            left, right = right, left
        bits = int.from_bytes(struct.pack("<d", height), "little")
        token1 = _mix64(
            (
                (left * 0x9E3779B97F4A7C15)
                ^ (right * 0xC2B2AE3D27D4EB4F)
                ^ bits
            )
            & _MASK64
        )
        token2 = _mix64(
            (
                bits
                ^ (left << 32)
                ^ right
                ^ ((left + right) << 16)
            )
            & _MASK64
        )
        token3 = _mix64(
            token1 ^ _rotl64(token2, 17) ^ 0xD6E8FEB86659FD93
        )
        token4 = _mix64(
            token2 ^ _rotl64(token1, 41) ^ 0xA5A3564E27F8862F
        )
        sum1 = (sum1 + token1) & _MASK64
        sum2 = (sum2 + token2) & _MASK64
        xor1 ^= token3
        xor2 ^= token4
        count += 1
    return count, sum1, sum2, xor1, xor2


def _fold_fingerprint(
    leaf_keys: Sequence[str],
    count: int,
    sum1: int,
    sum2: int,
    xor1: int,
    xor2: int,
) -> str:
    body = canonical_json(
        {
            "version": "stable-hac-edge-fold/1",
            "leaves": list(leaf_keys),
            "count": count,
            "sum1": f"{sum1:016x}",
            "sum2": f"{sum2:016x}",
            "xor1": f"{xor1:016x}",
            "xor2": f"{xor2:016x}",
        }
    )
    return digest_text((body,))


def _shard_fingerprint(records: Sequence[tuple[Any, Any, Any]]) -> str:
    canonical_records = []
    for left, right, height in records:
        left_key = _leaf_key(left)
        right_key = _leaf_key(right)
        if left_key > right_key:
            left_key, right_key = right_key, left_key
        canonical_records.append(
            (left_key, right_key, height_bits(_canonical_height(height)))
        )
    canonical_records.sort()
    return digest_text((canonical_json(canonical_records),))


@dataclass(frozen=True, slots=True)
class _LeafTable:
    leaves: tuple[Leaf, ...]
    key_to_rank: Mapping[str, int]
    key_to_id: Mapping[str, Any]
    input_rank: tuple[int, ...]

    @classmethod
    def from_nodes(cls, nodes: Iterable[Any]) -> "_LeafTable":
        values = list(nodes)
        keyed: list[tuple[tuple[int, Any], str, Any]] = []
        seen: dict[str, Any] = {}
        for value in values:
            key = _leaf_key(value)
            if key in seen:
                raise InvalidLeafError(f"duplicate leaf id: {value!r}")
            seen[key] = value
            keyed.append((_leaf_sort_key(value), key, value))
        keyed.sort(key=lambda item: (item[0], item[1]))
        leaves = tuple(
            Leaf(index=rank, leaf_id=value, key=key)
            for rank, (_, key, value) in enumerate(keyed)
        )
        key_to_rank = {leaf.key: leaf.index for leaf in leaves}
        return cls(
            leaves=leaves,
            key_to_rank=key_to_rank,
            key_to_id={leaf.key: leaf.leaf_id for leaf in leaves},
            input_rank=tuple(key_to_rank[_leaf_key(value)] for value in values),
        )

    def endpoint_rank(self, endpoint: Any, n: int) -> int:
        if isinstance(endpoint, bool):
            raise InvalidDistanceError("edge endpoint cannot be a bool")
        try:
            key = _leaf_key(endpoint)
        except InvalidLeafError:
            key = ""
        if key in self.key_to_rank:
            return self.key_to_rank[key]
        if isinstance(endpoint, int) and 0 <= endpoint < n:
            return self.input_rank[int(endpoint)]
        raise InvalidDistanceError(f"unknown edge endpoint: {endpoint!r}")


def _normalize_initial_clusters(
    clusters: Iterable[Any],
) -> tuple[list[Any], list[Any], dict[str, list[Any]]]:
    nodes: list[Any] = []
    ignored: list[Any] = []
    members_by_id: dict[str, list[Any]] = {}
    seen_ids: set[str] = set()
    for index, record in enumerate(clusters):
        if isinstance(record, Mapping):
            cluster_id = record.get("id", record.get("cluster_id"))
            members_value = record.get("members")
            if cluster_id is None:
                raise InvalidLeafError(f"cluster {index} is missing an id")
        elif isinstance(record, Sequence) and not isinstance(record, (str, bytes)):
            if len(record) != 2:
                raise InvalidLeafError("initial clusters must be (id, members)")
            cluster_id, members_value = record
        else:
            raise InvalidLeafError("initial clusters must be mappings or (id, members)")
        cluster_key = _leaf_key(cluster_id)
        if cluster_key in seen_ids:
            raise InvalidLeafError(f"duplicate initial cluster id: {cluster_id!r}")
        seen_ids.add(cluster_key)
        if members_value is None:
            members_value = [cluster_id]
        if isinstance(members_value, (str, bytes)) or not isinstance(
            members_value, Iterable
        ):
            raise InvalidLeafError("initial cluster members must be an iterable")
        members = list(members_value)
        if not members:
            ignored.append(cluster_id)
            continue
        nodes.append(cluster_id)
        members_by_id[cluster_key] = members
    return nodes, ignored, members_by_id


def _pair_records(pairs: Any) -> Iterable[tuple[Any, Any, Any]]:
    if isinstance(pairs, Mapping):
        for key, value in pairs.items():
            if isinstance(key, Sequence) and len(key) == 2:
                yield key[0], key[1], value
            else:
                raise InvalidDistanceError("pair mapping keys must be (left, right)")
        return
    for record in pairs:
        if isinstance(record, Mapping):
            try:
                left = record["left"] if "left" in record else record["a"]
                right = record["right"] if "right" in record else record["b"]
                if "distance" in record:
                    height = record["distance"]
                elif "height" in record:
                    height = record["height"]
                else:
                    height = record["d"]
            except KeyError as exc:
                raise InvalidDistanceError(
                    "pair mappings require left/a, right/b, and distance/height/d"
                ) from exc
            yield left, right, height
            continue
        try:
            left, right, height = record
        except (TypeError, ValueError) as exc:
            raise InvalidDistanceError("pair records must be (left, right, distance)") from exc
        yield left, right, height


def _condensed_records(n: int, values: Sequence[Any]) -> Iterable[tuple[int, int, Any]]:
    expected = n * (n - 1) // 2
    if len(values) != expected:
        raise InvalidDistanceError(
            f"condensed distance vector has {len(values)} values; expected {expected}"
        )
    position = 0
    for left in range(n):
        for right in range(left + 1, n):
            yield left, right, values[position]
            position += 1


def _dense_records(matrix: Sequence[Sequence[Any]]) -> tuple[int, Iterable[tuple[int, int, Any]]]:
    n = len(matrix)
    rows: list[Sequence[Any]] = []
    for row in matrix:
        try:
            length = len(row)
        except TypeError as exc:
            raise InvalidDistanceError("distance matrix rows must be sequences") from exc
        if length != n:
            raise InvalidDistanceError("distance matrix must be square")
        rows.append(row)

    def records() -> Iterable[tuple[int, int, Any]]:
        for left in range(n):
            for right in range(left + 1, n):
                upper = rows[left][right]
                lower = rows[right][left]
                first = _canonical_height(upper)
                second = _canonical_height(lower)
                if first != second:
                    raise InvalidDistanceError(
                        f"asymmetric distance at ({left}, {right}): {first!r} != {second!r}"
                    )
                yield left, right, first

    return n, records()


def _edge_input(
    table: _LeafTable,
    pairs: Iterable[tuple[Any, Any, Any]],
    *,
    conflict_tolerance: float = 0.0,
    require_nonnegative: bool = False,
) -> tuple[
    dict[tuple[int, int], tuple[float, str, Any, Any]],
    dict[str, int],
]:
    """Normalize one shard, retaining one record per undirected pair."""
    n = len(table.leaves)
    edges: dict[tuple[int, int], tuple[float, str, Any, Any]] = {}
    counters = {
        "received_pair_records": 0,
        "accepted_pair_records": 0,
        "self_pair_records": 0,
        "duplicate_pair_records": 0,
        "tolerance_merged_records": 0,
    }
    tolerance = float(conflict_tolerance)
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise InvalidDistanceError("conflict_tolerance must be finite and nonnegative")
    for left_value, right_value, distance in pairs:
        counters["received_pair_records"] += 1
        height = _canonical_height(distance)
        if require_nonnegative and height < 0.0:
            raise InvalidDistanceError("single-linkage distances must be nonnegative")
        left_rank = table.endpoint_rank(left_value, n)
        right_rank = table.endpoint_rank(right_value, n)
        if left_rank == right_rank:
            counters["self_pair_records"] += 1
            continue
        if left_rank > right_rank:
            left_rank, right_rank = right_rank, left_rank
        key = (left_rank, right_rank)
        edge_key = _edge_identity((table.leaves[left_rank].key, table.leaves[right_rank].key))
        previous = edges.get(key)
        if previous is not None:
            old_height = previous[0]
            if height_bits(old_height) == height_bits(height):
                counters["duplicate_pair_records"] += 1
                counters["accepted_pair_records"] += 1
                continue
            difference = abs(old_height - height)
            scale = max(1.0, abs(old_height), abs(height))
            if tolerance > 0.0 and difference <= tolerance * scale:
                canonical = min(old_height, height)
                edges[key] = (canonical, edge_key, table.leaves[left_rank].leaf_id, table.leaves[right_rank].leaf_id)
                counters["duplicate_pair_records"] += 1
                counters["tolerance_merged_records"] += 1
                counters["accepted_pair_records"] += 1
                continue
            raise ConflictingDistanceError(
                f"pair ({table.leaves[left_rank].leaf_id!r}, "
                f"{table.leaves[right_rank].leaf_id!r}) has conflicting distances "
                f"{old_height!r} and {height!r}"
            )
        edges[key] = (
            height,
            edge_key,
            table.leaves[left_rank].leaf_id,
            table.leaves[right_rank].leaf_id,
        )
        counters["accepted_pair_records"] += 1
    return edges, counters


def _edge_fingerprint(
    table: _LeafTable,
    edges: Mapping[tuple[int, int], tuple[float, str, Any, Any]],
) -> str:
    count, sum1, sum2, xor1, xor2 = _fold_edges(
        (left, right, value[0]) for (left, right), value in edges.items()
    )
    return _fold_fingerprint(
        [leaf.key for leaf in table.leaves],
        count,
        sum1,
        sum2,
        xor1,
        xor2,
    )


def _build_hierarchy(
    table: _LeafTable,
    edges: Mapping[tuple[int, int], tuple[float, str, Any, Any]],
    *,
    ingestion_stats: Mapping[str, Any] | None = None,
    dedupe_shards: bool = True,
    input_fingerprint_override: str | None = None,
) -> Hierarchy:
    n = len(table.leaves)
    input_fingerprint = input_fingerprint_override or _edge_fingerprint(table, edges)
    if n == 0:
        stats = dict(ingestion_stats or {})
        stats.update(
            {
                "unique_distance_pairs": 0,
                "unique_edges": 0,
                "edges_processed": 0,
                "merge_count": 0,
                "cycle_edges": 0,
                "tail_edges_flushed": True,
                "tie_group_count": 0,
                "tie_recheck_count": 0,
                "tie_recheck_failures": 0,
                "max_tie_size": 0,
                "dedupe_shards": dedupe_shards,
                "input_fingerprint": input_fingerprint,
                "double_counted_edges": 0,
            }
        )
        return Hierarchy(
            leaves=(),
            merges=(),
            ties=(),
            roots=(),
            run_fingerprint=digest_text((SCHEMA_VERSION, input_fingerprint, "empty")),
            stats=stats,
        )

    parent = list(range(n))
    sizes = [1] * n
    members: list[list[tuple[str, Any]]] = [
        [(leaf.key, leaf.leaf_id)] for leaf in table.leaves
    ]
    cluster_ids = [cluster_identity((leaf.key,)) for leaf in table.leaves]

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != index:
            next_index = parent[index]
            parent[index] = root
            index = next_index
        return root

    ordered_edges = sorted(
        edges.items(),
        key=lambda item: (
            item[1][0],
            item[0][0],
            item[0][1],
        ),
    )
    merge_builders: list[dict[str, Any]] = []
    cycle_edges = 0
    for (left_rank, right_rank), (height, edge_key, edge_left, edge_right) in ordered_edges:
        left_root = find(left_rank)
        right_root = find(right_rank)
        if left_root == right_root:
            cycle_edges += 1
            continue
        if cluster_ids[left_root] <= cluster_ids[right_root]:
            first_root, second_root = left_root, right_root
        else:
            first_root, second_root = right_root, left_root
        first_members = members[first_root]
        second_members = members[second_root]
        merged: list[tuple[str, Any]] = []
        first_pos = 0
        second_pos = 0
        while first_pos < len(first_members) and second_pos < len(second_members):
            if first_members[first_pos][0] <= second_members[second_pos][0]:
                merged.append(first_members[first_pos])
                first_pos += 1
            else:
                merged.append(second_members[second_pos])
                second_pos += 1
        merged.extend(first_members[first_pos:])
        merged.extend(second_members[second_pos:])
        member_keys = tuple(item[0] for item in merged)
        new_cluster_id = cluster_identity(member_keys)
        merge_builders.append(
            {
                "step": len(merge_builders),
                "height": height,
                "cluster_id": new_cluster_id,
                "left_id": cluster_ids[first_root],
                "right_id": cluster_ids[second_root],
                "members": tuple(item[1] for item in merged),
                "member_keys": member_keys,
                "edge_key": edge_key,
                "edge_left": edge_left,
                "edge_right": edge_right,
            }
        )
        if sizes[first_root] < sizes[second_root]:
            first_root, second_root = second_root, first_root
        parent[second_root] = first_root
        sizes[first_root] += sizes[second_root]
        members[first_root] = merged
        cluster_ids[first_root] = new_cluster_id
        members[second_root] = []

    merges: list[Merge] = []
    ties: list[TieGroup] = []
    position = 0
    tie_failures = 0
    while position < len(merge_builders):
        bits = height_bits(merge_builders[position]["height"])
        end = position + 1
        while end < len(merge_builders) and height_bits(merge_builders[end]["height"]) == bits:
            end += 1
        group = merge_builders[position:end]
        edge_keys = tuple(item["edge_key"] for item in group)
        tie_id = "t_" + digest_text((bits, *edge_keys))[:20]
        for rank, item in enumerate(group, start=1):
            merges.append(
                Merge(
                    step=item["step"],
                    height=item["height"],
                    cluster_id=item["cluster_id"],
                    left_id=item["left_id"],
                    right_id=item["right_id"],
                    members=item["members"],
                    member_keys=item["member_keys"],
                    edge_key=item["edge_key"],
                    edge_left=item["edge_left"],
                    edge_right=item["edge_right"],
                    tie_id=tie_id,
                    tie_rank=rank,
                    tie_size=len(group),
                )
            )
        rechecked = all(height_bits(item["height"]) == bits for item in group)
        if not rechecked:
            tie_failures += 1
        ties.append(
            TieGroup(
                tie_id=tie_id,
                height=group[0]["height"],
                merge_steps=tuple(item["step"] for item in group),
                edge_keys=edge_keys,
            )
        )
        position = end

    roots = sorted({cluster_ids[find(index)] for index in range(n)})
    root_member_keys = {
        cluster_ids[find(index)]: members[find(index)]
        for index in range(n)
    }
    roots.sort(key=lambda cid: root_member_keys[cid][0][0])
    stats = dict(ingestion_stats or {})
    stats.update(
        {
            "unique_distance_pairs": len(edges),
            "unique_edges": len(edges),
            "edges_processed": len(ordered_edges),
            "merge_count": len(merges),
            "cycle_edges": cycle_edges,
            "tail_edges_flushed": len(ordered_edges) == len(edges),
            "tie_group_count": len(ties),
            "tie_recheck_count": len(ties),
            "tie_recheck_failures": tie_failures,
            "max_tie_size": max((tie.size for tie in ties), default=0),
            "dedupe_shards": dedupe_shards,
            "input_fingerprint": input_fingerprint,
        }
    )
    stats["double_counted_edges"] = 0
    run_body = {
        "input_fingerprint": input_fingerprint,
        "merges": [
            [
                merge.cluster_id,
                merge.left_id,
                merge.right_id,
                height_bits(merge.height),
                merge.edge_key,
            ]
            for merge in merges
        ],
        "roots": roots,
    }
    run_fingerprint = digest_text((canonical_json(run_body),))
    return Hierarchy(
        leaves=table.leaves,
        merges=tuple(merges),
        ties=tuple(ties),
        roots=tuple(roots),
        run_fingerprint=run_fingerprint,
        stats=stats,
    )


class HierarchyBuilder:
    """Incremental shard collector with deterministic replay snapshots."""

    def __init__(
        self,
        nodes: Iterable[Any],
        *,
        conflict_tolerance: float = 0.0,
        require_nonnegative: bool = False,
        dedupe_shards: bool = True,
    ) -> None:
        self._table = _LeafTable.from_nodes(nodes)
        self.conflict_tolerance = float(conflict_tolerance)
        self.require_nonnegative = bool(require_nonnegative)
        self.dedupe_shards = bool(dedupe_shards)
        self._edges: dict[tuple[int, int], tuple[float, str, Any, Any]] = {}
        self._counters: dict[str, int] = {
            "received_pair_records": 0,
            "accepted_pair_records": 0,
            "self_pair_records": 0,
            "duplicate_pair_records": 0,
            "tolerance_merged_records": 0,
            "shard_count": 0,
            "duplicate_shards": 0,
        }
        self._shards: dict[str, str] = {}
        self._shard_serial = 0
        self._finished: Hierarchy | None = None

    @property
    def leaf_count(self) -> int:
        return len(self._table.leaves)

    @property
    def unique_pair_count(self) -> int:
        return len(self._edges)

    def feed_shard(
        self,
        pairs: Iterable[tuple[Any, Any, Any]],
        *,
        shard_id: str | None = None,
    ) -> "HierarchyBuilder":
        if self._finished is not None:
            raise SnapshotError("cannot feed a finished builder")
        materialized = list(_pair_records(pairs))
        if shard_id is None:
            shard_id = f"shard_{self._shard_serial}"
        self._shard_serial += 1
        shard_id = str(shard_id)
        fingerprint = _shard_fingerprint(materialized)
        prior = self._shards.get(shard_id)
        if prior is not None:
            self._counters["duplicate_shards"] += 1
            if self.dedupe_shards:
                if prior != fingerprint:
                    raise SnapshotError(f"shard id {shard_id!r} was replayed with different data")
                return self
            if prior != fingerprint:
                raise SnapshotError(f"shard id {shard_id!r} has conflicting fingerprints")
        self._shards[shard_id] = fingerprint
        self._counters["shard_count"] += 1
        shard_edges, shard_counters = _edge_input(
            self._table,
            materialized,
            conflict_tolerance=self.conflict_tolerance,
            require_nonnegative=self.require_nonnegative,
        )
        for key, value in shard_edges.items():
            if key not in self._edges:
                self._edges[key] = value
                continue
            old_height = self._edges[key][0]
            new_height = value[0]
            if height_bits(old_height) == height_bits(new_height):
                self._counters["duplicate_pair_records"] += 1
                continue
            difference = abs(old_height - new_height)
            scale = max(1.0, abs(old_height), abs(new_height))
            if self.conflict_tolerance > 0.0 and difference <= self.conflict_tolerance * scale:
                canonical = min(old_height, new_height)
                self._edges[key] = (
                    canonical,
                    self._edges[key][1],
                    self._edges[key][2],
                    self._edges[key][3],
                )
                self._counters["tolerance_merged_records"] += 1
                continue
            raise ConflictingDistanceError(
                f"pair {key} was reported with {old_height!r} and {new_height!r}"
            )
        for name in (
            "received_pair_records",
            "accepted_pair_records",
            "self_pair_records",
            "duplicate_pair_records",
            "tolerance_merged_records",
        ):
            self._counters[name] += shard_counters[name]
        return self

    add_pairs = feed_shard
    add_shard = feed_shard

    def merge(self, other: "HierarchyBuilder") -> "HierarchyBuilder":
        if [leaf.key for leaf in self._table.leaves] != [
            leaf.key for leaf in other._table.leaves
        ]:
            raise SnapshotError("cannot merge builders with different leaves")
        if self._finished is not None:
            raise SnapshotError("cannot merge into a finished builder")
        records = [
            (
                self._table.leaves[left].leaf_id,
                self._table.leaves[right].leaf_id,
                value[0],
            )
            for (left, right), value in sorted(other._edges.items())
        ]
        if records:
            self.feed_shard(records, shard_id=f"merged_{id(other)}")
        return self

    def snapshot(self) -> dict[str, Any]:
        body = {
            "snapshot_version": _SNAPSHOT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "nodes": [leaf.leaf_id for leaf in self._table.leaves],
            "pairs": [
                [
                    self._table.leaves[left].leaf_id,
                    self._table.leaves[right].leaf_id,
                    value[0],
                ]
                for (left, right), value in sorted(self._edges.items())
            ],
            "shards": dict(sorted(self._shards.items())),
            "counters": dict(self._counters),
            "conflict_tolerance": self.conflict_tolerance,
            "require_nonnegative": self.require_nonnegative,
            "dedupe_shards": self.dedupe_shards,
        }
        body["checksum"] = digest_text((canonical_json(body),))
        return body

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        expected_nodes: Iterable[Any] | None = None,
    ) -> "HierarchyBuilder":
        if snapshot.get("snapshot_version") != _SNAPSHOT_VERSION:
            raise SnapshotError("unsupported snapshot version")
        body = dict(snapshot)
        checksum = body.pop("checksum", None)
        if checksum != digest_text((canonical_json(body),)):
            raise SnapshotError("snapshot checksum mismatch")
        try:
            nodes = body["nodes"]
            pairs = body["pairs"]
        except KeyError as exc:
            raise SnapshotError("snapshot is missing nodes or pairs") from exc
        builder = cls(
            nodes,
            conflict_tolerance=float(body.get("conflict_tolerance", 0.0)),
            require_nonnegative=bool(body.get("require_nonnegative", False)),
            dedupe_shards=bool(body.get("dedupe_shards", True)),
        )
        if expected_nodes is not None:
            expected = _LeafTable.from_nodes(expected_nodes)
            if [leaf.key for leaf in expected.leaves] != [
                leaf.key for leaf in builder._table.leaves
            ]:
                raise SnapshotError("snapshot leaves differ from expected_nodes")
        builder.feed_shard(_pair_records(pairs), shard_id="__snapshot__")
        builder._shards = {str(key): str(value) for key, value in body.get("shards", {}).items()}
        builder._counters.update(
            {str(key): int(value) for key, value in body.get("counters", {}).items()}
        )
        return builder

    def finish(self) -> Hierarchy:
        if self._finished is None:
            self._finished = _build_hierarchy(
                self._table,
                self._edges,
                ingestion_stats=self._counters,
                dedupe_shards=self.dedupe_shards,
            )
        return self._finished


def _infer_node_count(pairs: Sequence[tuple[Any, Any, Any]]) -> int:
    highest = -1
    observed = False
    for left, right, _ in pairs:
        for value in (left, right):
            observed = True
            if isinstance(value, int) and not isinstance(value, bool):
                highest = max(highest, value)
    if not observed:
        return 0
    if highest < 0:
        raise InvalidLeafError("nodes are required when pair endpoints are not indices")
    return highest + 1


def cluster(
    nodes: Iterable[Any] | None = None,
    *,
    n: int | None = None,
    pairs: Any = None,
    matrix: Sequence[Sequence[Any]] | None = None,
    condensed: Sequence[Any] | None = None,
    shards: Iterable[Any] | None = None,
    shard_ids: Iterable[str] | None = None,
    clusters: Iterable[Any] | None = None,
    conflict_tolerance: float = 0.0,
    require_nonnegative: bool = False,
) -> Hierarchy:
    """Build the canonical single-linkage hierarchy.

    Exactly one of ``pairs``, ``matrix``, or ``condensed`` must provide the
    distances.  ``shards`` is an ordered list of pair iterables; the shard
    order is irrelevant and shard ids make recovery replay idempotent.
    """
    materialized: list[tuple[Any, Any, Any]] = []
    node_list = list(nodes) if nodes is not None else None
    indexed_source = matrix is not None or condensed is not None
    ignored_empty_clusters: list[Any] = []
    initial_members: dict[str, list[Any]] = {}
    if clusters is not None:
        if node_list is not None:
            raise InvalidLeafError("provide nodes or clusters, not both")
        node_list, ignored_empty_clusters, initial_members = _normalize_initial_clusters(
            clusters
        )
    shard_values = list(shards) if shards is not None else None
    if pairs is not None:
        materialized = list(_pair_records(pairs))
    provided = sum(value is not None for value in (pairs, matrix, condensed))
    if provided > 1:
        raise InvalidDistanceError("provide exactly one distance source")

    if matrix is not None:
        if isinstance(matrix, (str, bytes)) or not hasattr(matrix, "__len__"):
            raise InvalidDistanceError("matrix must be a square sequence of rows")
        if len(matrix) == 0:
            matrix_n = 0 if n is None else n
            materialized = []
        else:
            first = matrix[0]
        if len(matrix) and (first is None or isinstance(first, (int, float, bool))):
            if n is None and node_list is not None:
                n = len(node_list)
            if n is None:
                raise InvalidDistanceError("n is required for a condensed matrix")
            materialized = list(_condensed_records(n, matrix))
            matrix_n = n
        elif len(matrix):
            matrix_n, records = _dense_records(matrix)
            materialized = list(records)
            if n is not None and n != matrix_n:
                raise InvalidDistanceError("n does not match the distance matrix")
    elif condensed is not None:
        if n is None and node_list is not None:
            n = len(node_list)
        if n is None:
            raise InvalidDistanceError("n is required for a condensed vector")
        materialized = list(_condensed_records(n, condensed))
        matrix_n = n
    else:
        matrix_n = n
        if matrix_n is None and node_list is None:
            inference_records = list(materialized)
            if shard_values is not None:
                materialized_shards: list[list[tuple[Any, Any, Any]]] = []
                for shard in shard_values:
                    records = list(_pair_records(shard))
                    materialized_shards.append(records)
                    inference_records.extend(records)
                shard_values = materialized_shards
            matrix_n = _infer_node_count(inference_records)

    if node_list is None:
        if matrix_n is None:
            matrix_n = _infer_node_count(materialized)
        node_values: Iterable[Any] = range(matrix_n)
    else:
        node_values = node_list
        if matrix_n is None:
            matrix_n = len(node_list)
    if indexed_source and node_list is not None:
        materialized = [
            (node_list[left], node_list[right], height)
            for left, right, height in materialized
        ]
    builder = HierarchyBuilder(
        node_values,
        conflict_tolerance=conflict_tolerance,
        require_nonnegative=require_nonnegative,
    )
    if matrix_n is not None and builder.leaf_count != matrix_n:
        raise InvalidLeafError("node count does not match the distances")
    if materialized:
        builder.feed_shard(materialized, shard_id="pairs")
    if shard_values is not None:
        ids = iter(shard_ids) if shard_ids is not None else None
        for index, shard in enumerate(shard_values):
            id_value = next(ids) if ids is not None else f"shard_{index}"
            builder.feed_shard(shard, shard_id=id_value)
    hierarchy = builder.finish()
    if ignored_empty_clusters or initial_members:
        stats = dict(hierarchy.stats)
        stats["ignored_empty_clusters"] = list(ignored_empty_clusters)
        stats["ignored_empty_cluster_count"] = len(ignored_empty_clusters)
        stats["initial_clusters"] = [
            {
                "id": cluster_id,
                "members": initial_members[key],
            }
            for cluster_id, key in sorted(
                (
                    (value, _leaf_key(value))
                    for value in (node_list or ())
                    if _leaf_key(value) in initial_members
                ),
                key=lambda item: _leaf_sort_key(item[0]),
            )
        ]
        hierarchy = replace(hierarchy, stats=stats)
    return hierarchy


def cluster_dense(
    matrix: Sequence[Sequence[Any]],
    nodes: Iterable[Any] | None = None,
    *,
    backend: str = "auto",
    **kwargs: Any,
) -> Hierarchy:
    """Cluster a square dense distance matrix.

    ``backend="auto"`` switches to the bounded-state native path for matrices
    with at least 256 leaves when no Python-only options were supplied.
    """
    if backend not in ("auto", "python", "native"):
        raise InvalidDistanceError("backend must be auto, python, or native")
    n = len(matrix)
    square = n == 0 or not isinstance(matrix[0], (int, float, bool))
    should_try_native = backend == "native" or (
        backend == "auto" and n >= 256 and square and not kwargs
    )
    if should_try_native:
        if kwargs:
            raise InvalidDistanceError(
                "native dense backend does not accept Python-only options"
            )
        from .native import NativeUnavailableError, cluster_dense_native

        try:
            return cluster_dense_native(matrix, nodes)
        except NativeUnavailableError:
            if backend == "native":
                raise
    return cluster(nodes, matrix=matrix, **kwargs)


def cluster_points(
    points: Sequence[Sequence[Any]],
    *,
    nodes: Iterable[Any] | None = None,
    metric: Any = "euclidean",
    **kwargs: Any,
) -> Hierarchy:
    """Build single linkage from points using a deterministic full oracle."""
    if not points:
        return cluster(nodes if nodes is not None else (), pairs=[])
    dimensions = len(points[0])
    for point in points:
        if len(point) != dimensions:
            raise InvalidDistanceError("all points must have the same dimension")

    def distance(first: Sequence[Any], second: Sequence[Any]) -> float:
        if callable(metric):
            return float(metric(first, second))
        if metric == "euclidean":
            return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first, second)))
        if metric == "squared_euclidean":
            return sum((float(a) - float(b)) ** 2 for a, b in zip(first, second))
        if metric == "manhattan":
            return sum(abs(float(a) - float(b)) for a, b in zip(first, second))
        raise InvalidDistanceError(f"unknown metric: {metric!r}")

    records = [
        (left, right, distance(points[left], points[right]))
        for left in range(len(points))
        for right in range(left + 1, len(points))
    ]
    node_values = (
        list(nodes) if nodes is not None else list(range(len(points)))
    )
    if len(node_values) != len(points):
        raise InvalidLeafError("node count does not match the points")
    mapped_records = [
        (node_values[left], node_values[right], height)
        for left, right, height in records
    ]
    return cluster(node_values, pairs=mapped_records, **kwargs)


def build_hierarchy(*args: Any, **kwargs: Any) -> Hierarchy:
    """Alias for :func:`cluster`."""
    return cluster(*args, **kwargs)


def reference_hierarchy(*args: Any, **kwargs: Any) -> Hierarchy:
    """Run the independent whole-input reference implementation."""
    from .reference import reference_hierarchy as reference_impl

    return reference_impl(*args, **kwargs)



