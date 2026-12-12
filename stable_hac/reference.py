"""Independent whole-input reference for canonical single linkage.

This module deliberately uses a slow component scan instead of the union-find
path in :mod:`stable_hac.core`.  It is the differential oracle for tests.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
import math
from typing import Any

from .core import (
    _LeafTable,
    _canonical_height,
    _condensed_records,
    _dense_records,
    _edge_fingerprint,
    _edge_input,
    _infer_node_count,
    _leaf_key,
    _leaf_sort_key,
    _normalize_initial_clusters,
    _pair_records,
)
from .errors import InvalidDistanceError
from .model import (
    SCHEMA_VERSION,
    Hierarchy,
    Merge,
    TieGroup,
    canonical_json,
    cluster_identity,
    digest_text,
    height_bits,
)


class _Component:
    __slots__ = ("cluster_id", "items", "members", "keys")

    def __init__(self, key: str, member_id: Any) -> None:
        self.keys = [key]
        self.items = [(key, member_id)]
        self.members = [member_id]
        self.cluster_id = cluster_identity(self.keys)

    def absorb(self, other: "_Component") -> str:
        self.items = sorted(self.items + other.items, key=lambda item: item[0])
        self.keys = [item[0] for item in self.items]
        self.members = [item[1] for item in self.items]
        self.cluster_id = cluster_identity(self.keys)
        return self.cluster_id


def _materialize(
    nodes: Iterable[Any] | None,
    n: int | None,
    pairs: Any,
    matrix: Sequence[Sequence[Any]] | None,
    condensed: Sequence[Any] | None,
) -> tuple[list[Any] | None, int | None, list[tuple[Any, Any, Any]]]:
    if sum(value is not None for value in (pairs, matrix, condensed)) != 1:
        raise InvalidDistanceError("provide exactly one of pairs, matrix, or condensed")
    node_list = list(nodes) if nodes is not None else None
    materialized: list[tuple[Any, Any, Any]] = []
    matrix_n = n
    if pairs is not None:
        materialized = list(_pair_records(pairs))
    elif matrix is not None:
        if len(matrix) == 0:
            if matrix_n is None:
                matrix_n = 0
            materialized = []
        else:
            first = matrix[0]
        if len(matrix) and (first is None or isinstance(first, (int, float, bool))):
            if matrix_n is None and node_list is not None:
                matrix_n = len(node_list)
            if matrix_n is None:
                raise InvalidDistanceError("n is required for a condensed matrix")
            materialized = list(_condensed_records(matrix_n, matrix))
        elif len(matrix):
            matrix_n, records = _dense_records(matrix)
            materialized = list(records)
    elif condensed is not None:
        if matrix_n is None and node_list is not None:
            matrix_n = len(node_list)
        if matrix_n is None:
            raise InvalidDistanceError("n is required for a condensed vector")
        materialized = list(_condensed_records(matrix_n, condensed))
    if matrix_n is None:
        if node_list is None:
            matrix_n = _infer_node_count(materialized)
        else:
            matrix_n = len(node_list)
    if node_list is not None and len(node_list) != matrix_n:
        raise InvalidDistanceError("node count does not match the distances")
    return node_list, matrix_n, materialized


def reference_hierarchy(
    nodes: Iterable[Any] | None = None,
    *,
    n: int | None = None,
    pairs: Any = None,
    matrix: Sequence[Sequence[Any]] | None = None,
    condensed: Sequence[Any] | None = None,
    conflict_tolerance: float = 0.0,
    require_nonnegative: bool = False,
    clusters: Iterable[Any] | None = None,
    **_unused: Any,
) -> Hierarchy:
    """Return the whole-input reference hierarchy."""
    ignored_empty_clusters: list[Any] = []
    initial_members: dict[str, list[Any]] = {}
    if clusters is not None:
        if nodes is not None:
            raise InvalidDistanceError("provide nodes or clusters, not both")
        nodes, ignored_empty_clusters, initial_members = _normalize_initial_clusters(
            clusters
        )
    node_list, matrix_n, records = _materialize(nodes, n, pairs, matrix, condensed)
    if node_list is None:
        node_list = list(range(matrix_n or 0))
    elif matrix is not None or condensed is not None:
        records = [
            (node_list[left], node_list[right], height)
            for left, right, height in records
        ]
    table = _LeafTable.from_nodes(node_list)
    edges, counters = _edge_input(
        table,
        records,
        conflict_tolerance=conflict_tolerance,
        require_nonnegative=require_nonnegative,
    )
    input_fingerprint = _edge_fingerprint(table, edges)
    if not table.leaves:
        stats = dict(counters)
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
                "dedupe_shards": True,
                "input_fingerprint": input_fingerprint,
                "double_counted_edges": 0,
            }
        )
        if ignored_empty_clusters:
            stats["ignored_empty_clusters"] = list(ignored_empty_clusters)
            stats["ignored_empty_cluster_count"] = len(ignored_empty_clusters)
            stats["initial_clusters"] = []
        return Hierarchy(
            leaves=(),
            merges=(),
            ties=(),
            roots=(),
            run_fingerprint=digest_text((SCHEMA_VERSION, input_fingerprint, "empty")),
            stats=stats,
        )

    components: dict[int, _Component] = {
        rank: _Component(leaf.key, leaf.leaf_id) for rank, leaf in enumerate(table.leaves)
    }
    owner = list(range(len(table.leaves)))
    merge_data: list[dict[str, Any]] = []
    cycle_edges = 0
    ordered = sorted(
        edges.items(),
        key=lambda item: (item[1][0], item[0][0], item[0][1]),
    )
    for (left_rank, right_rank), (height, edge_key, edge_left, edge_right) in ordered:
        left_owner = owner[left_rank]
        right_owner = owner[right_rank]
        if left_owner == right_owner:
            cycle_edges += 1
            continue
        left_component = components[left_owner]
        right_component = components[right_owner]
        if left_component.cluster_id <= right_component.cluster_id:
            first_owner, second_owner = left_owner, right_owner
            first_component, second_component = left_component, right_component
        else:
            first_owner, second_owner = right_owner, left_owner
            first_component, second_component = right_component, left_component
        left_id = first_component.cluster_id
        right_id = second_component.cluster_id
        new_id = first_component.absorb(second_component)
        merge_data.append(
            {
                "step": len(merge_data),
                "height": height,
                "cluster_id": new_id,
                "left_id": left_id,
                "right_id": right_id,
                "members": tuple(first_component.members),
                "member_keys": tuple(first_component.keys),
                "edge_key": edge_key,
                "edge_left": edge_left,
                "edge_right": edge_right,
            }
        )
        del components[second_owner]
        for rank, current in enumerate(owner):
            if current == second_owner:
                owner[rank] = first_owner

    merges: list[Merge] = []
    ties: list[TieGroup] = []
    position = 0
    tie_failures = 0
    while position < len(merge_data):
        bits = height_bits(merge_data[position]["height"])
        end = position + 1
        while end < len(merge_data) and height_bits(merge_data[end]["height"]) == bits:
            end += 1
        group = merge_data[position:end]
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
        if not all(height_bits(item["height"]) == bits for item in group):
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

    roots = [
        component.cluster_id
        for component in sorted(components.values(), key=lambda item: item.keys[0])
    ]
    stats = dict(counters)
    stats.update(
        {
            "unique_distance_pairs": len(edges),
            "unique_edges": len(edges),
            "edges_processed": len(ordered),
            "merge_count": len(merges),
            "cycle_edges": cycle_edges,
            "tail_edges_flushed": len(ordered) == len(edges),
            "tie_group_count": len(ties),
            "tie_recheck_count": len(ties),
            "tie_recheck_failures": tie_failures,
            "max_tie_size": max((tie.size for tie in ties), default=0),
            "dedupe_shards": True,
            "input_fingerprint": input_fingerprint,
            "double_counted_edges": 0,
        }
    )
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
    hierarchy = Hierarchy(
        leaves=table.leaves,
        merges=tuple(merges),
        ties=tuple(ties),
        roots=tuple(roots),
        run_fingerprint=digest_text((canonical_json(run_body),)),
        stats=stats,
    )
    if ignored_empty_clusters or initial_members:
        stats = dict(hierarchy.stats)
        stats["ignored_empty_clusters"] = list(ignored_empty_clusters)
        stats["ignored_empty_cluster_count"] = len(ignored_empty_clusters)
        stats["initial_clusters"] = [
            {"id": cluster_id, "members": initial_members[key]}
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

