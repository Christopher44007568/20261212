from __future__ import annotations

import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from stable_hac import (
    ConflictingDistanceError,
    HierarchyBuilder,
    SnapshotError,
    cluster,
    cluster_dense,
    cluster_points,
    reference_hierarchy,
)


def merge_view(hierarchy):
    return [
        (
            merge.step,
            merge.height,
            merge.left_id,
            merge.right_id,
            merge.cluster_id,
            merge.members,
            merge.tie_id,
            merge.tie_rank,
        )
        for merge in hierarchy.merges
    ]


class BoundaryTests(unittest.TestCase):
    def test_empty_inputs(self):
        for hierarchy in (cluster(), cluster([], pairs=[]), cluster_dense([]), cluster_points([])):
            self.assertEqual(hierarchy.status, "empty")
            self.assertEqual(hierarchy.merges, ())
            self.assertEqual(hierarchy.roots, ())
            self.assertEqual(hierarchy.stats["unique_edges"], 0)
            self.assertTrue(hierarchy.stats["tail_edges_flushed"])

    def test_singleton_is_stable(self):
        first = cluster(["only"], pairs=[])
        second = cluster(["only"], pairs=[])
        self.assertEqual(first.status, "single")
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(len(first.roots), 1)
        self.assertEqual(len(first.merges), 0)

    def test_initial_empty_clusters_are_removed_and_singletons_remain(self):
        clusters = [
            {"id": "empty-a", "members": []},
            {"id": "one", "members": [10]},
            {"id": "two", "members": [20, 21]},
            {"id": "empty-b", "members": []},
        ]
        hierarchy = cluster(clusters=clusters, pairs=[("one", "two", 2.0)])
        self.assertEqual(hierarchy.stats["ignored_empty_clusters"], ["empty-a", "empty-b"])
        self.assertEqual(hierarchy.stats["ignored_empty_cluster_count"], 2)
        self.assertEqual([merge.members for merge in hierarchy.merges], [("one", "two")])
        self.assertEqual(
            hierarchy.stats["initial_clusters"],
            [
                {"id": "one", "members": [10]},
                {"id": "two", "members": [20, 21]},
            ],
        )
        reference = reference_hierarchy(clusters=clusters, pairs=[("one", "two", 2.0)])
        self.assertEqual(hierarchy.run_fingerprint, reference.run_fingerprint)

    def test_all_initial_clusters_empty(self):
        clusters = [{"id": "x", "members": []}, {"id": "y", "members": []}]
        hierarchy = cluster(clusters=clusters, pairs=[])
        self.assertEqual(hierarchy.status, "empty")
        self.assertEqual(hierarchy.stats["ignored_empty_clusters"], ["x", "y"])

    def test_disconnected_forest_keeps_tail_clusters(self):
        hierarchy = cluster(
            ["a", "b", "c", "d", "e"],
            pairs=[("a", "b", 1.0), ("d", "e", 1.0)],
        )
        self.assertEqual(hierarchy.status, "disconnected")
        self.assertEqual(len(hierarchy.merges), 2)
        self.assertEqual(len(hierarchy.roots), 3)
        member_sets = {frozenset(merge.members) for merge in hierarchy.merges}
        self.assertEqual(member_sets, {frozenset(("a", "b")), frozenset(("d", "e"))})

    def test_zero_and_negative_zero_are_same_height(self):
        first = cluster(["a", "b"], pairs=[("a", "b", 0.0)])
        second = cluster(["a", "b"], pairs=[("a", "b", -0.0)])
        self.assertEqual(first.run_fingerprint, second.run_fingerprint)
        self.assertEqual(first.merges[0].height_bits, "0000000000000000")

    def test_nonfinite_distance_is_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                cluster(["a", "b"], pairs=[("a", "b", value)])

    def test_duplicate_leaf_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            cluster(["a", "a"], pairs=[])


class TieTests(unittest.TestCase):
    def test_all_equal_distances_have_one_tie_group(self):
        nodes = list(range(12))
        pairs = [(left, right, 3.5) for left in nodes for right in nodes if left < right]
        hierarchy = cluster(nodes, pairs=pairs)
        self.assertEqual(len(hierarchy.merges), len(nodes) - 1)
        self.assertEqual(len(hierarchy.ties), 1)
        self.assertEqual(hierarchy.ties[0].size, len(nodes) - 1)
        self.assertTrue(all(merge.tie_id == hierarchy.ties[0].tie_id for merge in hierarchy.merges))
        self.assertEqual(
            [merge.tie_rank for merge in hierarchy.merges],
            list(range(1, len(nodes))),
        )
        self.assertEqual(hierarchy.stats["tie_recheck_failures"], 0)

    def test_equal_height_does_not_depend_on_arrival_order(self):
        nodes = list(range(15))
        pairs = [
            (left, right, float((left * 7 + right * 11) % 3))
            for left in nodes
            for right in nodes
            if left < right
        ]
        expected = cluster(nodes, pairs=pairs)
        rng = random.Random(20261212)
        for _ in range(20):
            shuffled = list(pairs)
            rng.shuffle(shuffled)
            actual = cluster(nodes, pairs=shuffled)
            self.assertEqual(merge_view(actual), merge_view(expected))
            self.assertEqual(actual.run_fingerprint, expected.run_fingerprint)

    def test_duplicate_distance_values_are_not_duplicate_pairs(self):
        nodes = list(range(10))
        pairs = [(left, right, 1.0) for left in nodes for right in nodes if left < right]
        hierarchy = cluster(nodes, pairs=pairs)
        self.assertEqual(hierarchy.stats["unique_edges"], 45)
        self.assertEqual(hierarchy.stats["duplicate_pair_records"], 0)
        self.assertEqual(hierarchy.stats["double_counted_edges"], 0)
        self.assertEqual(hierarchy.stats["max_tie_size"], 9)


class IngestionTests(unittest.TestCase):
    def test_exact_duplicate_pair_is_collapsed(self):
        pairs = [("a", "b", 1.0), ("b", "a", 1.0), ("b", "c", 2.0), ("c", "a", 3.0)]
        hierarchy = cluster(["a", "b", "c"], pairs=pairs)
        self.assertEqual(hierarchy.stats["unique_edges"], 3)
        self.assertEqual(hierarchy.stats["duplicate_pair_records"], 1)
        self.assertEqual(hierarchy.stats["received_pair_records"], 4)
        self.assertEqual(hierarchy.stats["edges_processed"], 3)

    def test_self_pairs_are_counted_but_ignored(self):
        hierarchy = cluster(
            ["a", "b"],
            pairs=[("a", "a", 99.0), ("a", "b", 1.0), ("b", "b", 0.0)],
        )
        self.assertEqual(hierarchy.stats["self_pair_records"], 2)
        self.assertEqual(hierarchy.stats["unique_edges"], 1)
        self.assertEqual(hierarchy.merges[0].height, 1.0)

    def test_conflicting_pair_identity_is_rejected(self):
        with self.assertRaises(ConflictingDistanceError):
            cluster(["a", "b"], pairs=[("a", "b", 1.0), ("b", "a", 1.5)])

    def test_tolerant_duplicate_uses_smaller_exact_height(self):
        first = cluster(
            ["a", "b"],
            pairs=[("a", "b", 1.0), ("b", "a", 1.0 + 1e-13)],
            conflict_tolerance=1e-12,
        )
        second = cluster(
            ["a", "b"],
            pairs=[("b", "a", 1.0 + 1e-13), ("a", "b", 1.0)],
            conflict_tolerance=1e-12,
        )
        self.assertEqual(first.merges[0].height, 1.0)
        self.assertEqual(first.run_fingerprint, second.run_fingerprint)
        self.assertEqual(first.stats["tolerance_merged_records"], 1)

    def test_node_order_does_not_change_identity(self):
        original = cluster(
            ["c", "a", "b", "d"],
            pairs=[("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0)],
        )
        reordered = cluster(
            ["d", "b", "a", "c"],
            pairs=[("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0)],
        )
        self.assertEqual(merge_view(original), merge_view(reordered))
        self.assertEqual(original.run_fingerprint, reordered.run_fingerprint)

    def test_integer_pair_positions_follow_input_order(self):
        nodes = ["c", "a", "b", "d"]
        by_position = cluster(
            nodes,
            pairs=[(1, 2, 1.0), (2, 0, 1.0), (0, 3, 1.0)],
        )
        by_identity = cluster(
            nodes,
            pairs=[("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0)],
        )
        self.assertEqual(merge_view(by_position), merge_view(by_identity))

    def test_dense_condensed_and_pair_forms_match(self):
        matrix = [
            [0.0, 1.0, 4.0, 2.0],
            [1.0, 0.0, 3.0, 5.0],
            [4.0, 3.0, 0.0, 6.0],
            [2.0, 5.0, 6.0, 0.0],
        ]
        condensed = [1.0, 4.0, 2.0, 3.0, 5.0, 6.0]
        pairs = [
            (left, right, matrix[left][right])
            for left in range(4)
            for right in range(left + 1, 4)
        ]
        expected = cluster(range(4), pairs=pairs)
        self.assertEqual(cluster_dense(matrix).run_fingerprint, expected.run_fingerprint)
        self.assertEqual(
            cluster(range(4), condensed=condensed).run_fingerprint,
            expected.run_fingerprint,
        )

    def test_dense_matrix_uses_node_identity_not_input_position(self):
        nodes = ["c", "a", "b", "d"]
        matrix = [
            [0.0, 1.0, 4.0, 2.0],
            [1.0, 0.0, 3.0, 5.0],
            [4.0, 3.0, 0.0, 6.0],
            [2.0, 5.0, 6.0, 0.0],
        ]
        hierarchy = cluster_dense(matrix, nodes)
        reference = reference_hierarchy(nodes, matrix=matrix)
        self.assertEqual(merge_view(hierarchy), merge_view(reference))
        self.assertEqual(hierarchy.run_fingerprint, reference.run_fingerprint)
        self.assertEqual(hierarchy.merges[0].members, ("a", "c"))

    def test_asymmetric_matrix_is_rejected(self):
        with self.assertRaises(ValueError):
            cluster_dense([[0.0, 1.0], [1.5, 0.0]])


if __name__ == "__main__":
    unittest.main()

