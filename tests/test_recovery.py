from __future__ import annotations

import array
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import arcface_shard as af

from test_core import arithmetic_binds, make_shards, max_diff, random_case


class RecoveryTests(unittest.TestCase):
    def test_shard_permutation_and_unsorted_rows_do_not_move_classes(self):
        classes, dim, samples = 15, 5, 11
        weights, embeddings, labels = random_case(classes, dim, samples, seed=41)
        binds = [[0, 4, 8], [1, 5, 9, 12], [2, 6, 10, 13], [3, 7, 11, 14]]
        shards = make_shards(weights, classes, dim, binds)
        rng = random.Random(42)
        rng.shuffle(shards)
        left_bank = af.restore_shards(
            shards, num_classes=classes, dim=dim
        )
        right_bank = af.restore_shards(
            reversed(shards), num_classes=classes, dim=dim
        )
        left = af.ArcFaceTrainer(bank=left_bank, threads=3)(embeddings, labels)
        right = af.ArcFaceTrainer(bank=right_bank, threads=3)(embeddings, labels)
        self.assertEqual(left_bank.coverage.checksum, right_bank.coverage.checksum)
        self.assertLess(max_diff(left.grad_weights, right.grad_weights), 1e-12)
        self.assertLess(max_diff(left.grad_embeddings, right.grad_embeddings), 1e-12)
        self.assertLess(max_diff(left.sample_losses, right.sample_losses), 1e-12)

    def test_snapshot_restore_keeps_global_class_order(self):
        classes, dim, samples = 12, 5, 7
        weights, embeddings, labels = random_case(classes, dim, samples, seed=43)
        bank = af.restore_shards(
            make_shards(weights, classes, dim, arithmetic_binds(classes, 4)),
            num_classes=classes,
            dim=dim,
        )
        snapshot = bank.to_snapshot()
        snapshot["shards"].reverse()
        restored = af.ClassBank.from_snapshot(snapshot)
        before = af.ArcFaceTrainer(bank=bank)(embeddings, labels)
        after = af.ArcFaceTrainer(bank=restored)(embeddings, labels)
        self.assertLess(max_diff(before.grad_weights, after.grad_weights), 1e-12)
        self.assertEqual(before.class_counts, after.class_counts)

    def test_rows_inside_a_shard_are_sorted_with_their_weights(self):
        classes, dim, samples = 7, 4, 6
        weights, embeddings, labels = random_case(classes, dim, samples, seed=48)
        ordered = af.restore_shards(
            [af.ClassShard(tuple(range(classes)), weights)],
            num_classes=classes,
            dim=dim,
        )
        ids = (5, 1, 6, 0, 3, 2, 4)
        rows = array.array("d")
        for class_id in ids:
            rows.extend(weights[class_id * dim : (class_id + 1) * dim])
        shuffled = af.restore_shards(
            [af.ClassShard(ids, rows, shard_id="row-permuted")],
            num_classes=classes,
            dim=dim,
        )
        left = af.ArcFaceTrainer(bank=ordered)(embeddings, labels)
        right = af.ArcFaceTrainer(bank=shuffled)(embeddings, labels)
        self.assertEqual(ordered.coverage.checksum, shuffled.coverage.checksum)
        self.assertLess(max_diff(left.grad_weights, right.grad_weights), 1e-12)
        self.assertLess(max_diff(left.sample_losses, right.sample_losses), 1e-12)

    def test_missing_tail_shard_is_rejected(self):
        classes, dim = 10, 6
        weights, embeddings, labels = random_case(classes, dim, 3, seed=44)
        tail_missing = [
            af.ClassShard(tuple(range(0, 5)), weights[: 5 * dim]),
            af.ClassShard(tuple(range(5, 8)), weights[5 * dim : 8 * dim]),
        ]
        with self.assertRaises(af.IncompleteCoverageError) as caught:
            af.restore_shards(tail_missing, num_classes=classes, dim=dim)
        self.assertEqual(caught.exception.missing, (8, 9))
        with self.assertRaises(af.IncompleteCoverageError):
            af.sharded_arcface(
                embeddings,
                labels,
                tail_missing,
                num_classes=classes,
                dim=dim,
            )

    def test_incomplete_mode_marks_speed_and_memory_invalid(self):
        classes, dim = 9, 5
        weights, embeddings, _ = random_case(classes, dim, 2, seed=45)
        labels = [0, 1]
        partial = [af.ClassShard(tuple(range(7)), weights[: 7 * dim])]
        result = af.sharded_arcface(
            embeddings,
            labels,
            partial,
            num_classes=classes,
            dim=dim,
            allow_incomplete=True,
        )
        self.assertFalse(result.coverage.complete)
        self.assertEqual(result.coverage.missing_class_ids, (7, 8))
        self.assertFalse(result.stats.speed_target_valid)
        self.assertFalse(result.stats.memory_target_valid)

    def test_missing_target_class_is_not_silently_completed(self):
        classes, dim = 8, 4
        weights, embeddings, _ = random_case(classes, dim, 2, seed=46)
        labels = [7, 0]
        partial = [af.ClassShard(tuple(range(7)), weights[: 7 * dim])]
        with self.assertRaises(af.MissingTargetClassError):
            af.sharded_arcface(
                embeddings,
                labels,
                partial,
                num_classes=classes,
                dim=dim,
                allow_incomplete=True,
            )

    def test_duplicate_global_class_id_is_rejected(self):
        shards = [
            af.ClassShard((0, 1), array.array("d", [1.0, 0.0, 0.0, 1.0])),
            af.ClassShard((1, 2), array.array("d", [0.0, 1.0, 1.0, 0.0])),
        ]
        with self.assertRaises(af.DuplicateClassError):
            af.restore_shards(shards, num_classes=3, dim=2)

    def test_class_counts_include_zero_count_tail_classes(self):
        classes, dim = 6, 3
        weights, embeddings, _ = random_case(classes, dim, 3, seed=47)
        bank = af.restore_shards(
            make_shards(weights, classes, dim, arithmetic_binds(classes, 2)),
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank)(embeddings, [0, 0, 1])
        self.assertEqual(result.class_counts, (2, 1, 0, 0, 0, 0))
        self.assertEqual(result.shard_class_counts, (2, 2, 2))


class NumericalGradientTests(unittest.TestCase):
    def test_finite_difference_of_embedding_and_weight(self):
        classes, dim = 4, 3
        weights = array.array(
            "d",
            [
                0.2,
                -0.7,
                0.4,
                0.9,
                0.1,
                -0.3,
                -0.2,
                0.5,
                0.8,
                0.3,
                -0.6,
                0.1,
            ],
        )
        embeddings = array.array("d", [0.8, -0.2, 0.5, -0.1, 0.7, 0.3])
        labels = [0, 2]
        bank = af.restore_shards(
            [af.ClassShard((0, 1), weights[:6]), af.ClassShard((2, 3), weights[6:])],
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank, threads=1)(embeddings, labels)
        epsilon = 1e-6

        def loss_with(which, index, delta):
            changed_embeddings = array.array("d", embeddings)
            changed_weights = array.array("d", weights)
            if which == "embedding":
                changed_embeddings[index] += delta
            else:
                changed_weights[index] += delta
            reference = af.full_vocab_reference(
                changed_embeddings,
                labels,
                changed_weights,
                num_classes=classes,
                dim=dim,
            )
            return reference.loss

        for which, index, analytic in (
            ("embedding", 1, result.grad_embeddings[1]),
            ("embedding", 4, result.grad_embeddings[4]),
            ("weight", 2, result.grad_weights[2]),
            ("weight", 9, result.grad_weights[9]),
        ):
            numerical = (
                loss_with(which, index, epsilon)
                - loss_with(which, index, -epsilon)
            ) / (2.0 * epsilon)
            self.assertLess(abs(numerical - analytic), 2e-6)
