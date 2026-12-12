from __future__ import annotations

import itertools
import random
import unittest

from stable_hac import HierarchyBuilder, SnapshotError, cluster


NODES = [f"n{index:02d}" for index in range(18)]


def _pairs(seed: int = 17):
    rng = random.Random(seed)
    records = []
    for left in range(len(NODES)):
        for right in range(left + 1, len(NODES)):
            if (left * 31 + right * 17) % 5 == 0:
                height = float((left + right) % 4)
            else:
                height = rng.choice([0.5, 1.0, 1.0, 2.0, 4.0])
            records.append((NODES[left], NODES[right], height))
    rng.shuffle(records)
    return records


class ShardOrderTests(unittest.TestCase):
    def test_every_shard_permutation_matches_full_reference(self):
        records = _pairs()
        shards = [records[position::7] for position in range(7)]
        expected = cluster(NODES, pairs=records)
        for permutation in itertools.islice(itertools.permutations(range(7)), 80):
            actual = cluster(NODES, shards=[shards[index] for index in permutation])
            self.assertEqual(actual.run_fingerprint, expected.run_fingerprint)
            self.assertEqual(actual.roots, expected.roots)
            self.assertEqual(
                [(merge.cluster_id, merge.height) for merge in actual.merges],
                [(merge.cluster_id, merge.height) for merge in expected.merges],
            )

    def test_builder_merge_and_interleaving(self):
        records = _pairs(19)
        whole = cluster(NODES, pairs=records)
        left = HierarchyBuilder(NODES)
        right = HierarchyBuilder(NODES)
        for index, record in enumerate(records):
            (left if index % 2 == 0 else right).feed_shard(
                [record], shard_id=f"record-{index}"
            )
        left.merge(right)
        self.assertEqual(left.finish().run_fingerprint, whole.run_fingerprint)

    def test_replayed_shard_id_is_idempotent(self):
        builder = HierarchyBuilder(NODES)
        shard = _pairs()[:37]
        builder.feed_shard(shard, shard_id="source-a")
        builder.feed_shard(list(reversed(shard)), shard_id="source-a")
        self.assertEqual(builder._counters["duplicate_shards"], 1)
        self.assertEqual(builder.unique_pair_count, len({tuple(sorted((a, b))) for a, b, _ in shard}))

    def test_same_shard_id_with_different_data_is_rejected(self):
        builder = HierarchyBuilder(NODES)
        builder.feed_shard(_pairs()[:10], shard_id="source-a")
        with self.assertRaises(SnapshotError):
            builder.feed_shard(_pairs()[:11], shard_id="source-a")

    def test_tail_edge_flush_is_explicit(self):
        records = [(f"n{index:02d}", f"n{index + 1:02d}", float(index)) for index in range(17)]
        builder = HierarchyBuilder(NODES)
        for shard_id, shard in enumerate([records[:8], records[8:16], records[16:]]):
            builder.feed_shard(shard, shard_id=f"s{shard_id}")
        hierarchy = builder.finish()
        self.assertTrue(hierarchy.stats["tail_edges_flushed"])
        self.assertEqual(hierarchy.stats["edges_processed"], 17)
        self.assertEqual(hierarchy.stats["unique_edges"], 17)
        self.assertEqual(len(hierarchy.merges), 17)
        self.assertLess(hierarchy.merges[-1].height, float("inf"))


class SnapshotTests(unittest.TestCase):
    def test_snapshot_roundtrip_and_resume(self):
        records = _pairs(23)
        whole = cluster(NODES, pairs=records)
        split = len(records) // 2
        builder = HierarchyBuilder(NODES)
        builder.feed_shard(records[:split], shard_id="first")
        snapshot = builder.snapshot()
        restored = HierarchyBuilder.from_snapshot(snapshot, expected_nodes=NODES)
        restored.feed_shard(records[split:], shard_id="second")
        self.assertEqual(restored.finish().run_fingerprint, whole.run_fingerprint)

    def test_snapshot_is_json_serializable(self):
        builder = HierarchyBuilder(NODES)
        builder.feed_shard(_pairs()[:25], shard_id="first")
        encoded = __import__("json").dumps(builder.snapshot(), sort_keys=True)
        self.assertIn("checksum", encoded)

    def test_tampered_snapshot_is_rejected(self):
        builder = HierarchyBuilder(NODES)
        builder.feed_shard(_pairs()[:25], shard_id="first")
        snapshot = builder.snapshot()
        snapshot["pairs"][0][2] += 1.0
        with self.assertRaises(SnapshotError):
            HierarchyBuilder.from_snapshot(snapshot)

    def test_wrong_expected_leaves_are_rejected(self):
        builder = HierarchyBuilder(NODES)
        builder.feed_shard(_pairs()[:5], shard_id="first")
        with self.assertRaises(SnapshotError):
            HierarchyBuilder.from_snapshot(builder.snapshot(), expected_nodes=NODES[:-1])


if __name__ == "__main__":
    unittest.main()

