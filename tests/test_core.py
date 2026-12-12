from __future__ import annotations

import array
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import arcface_shard as af


def random_case(classes=17, dim=7, samples=13, seed=3):
    rng = random.Random(seed)
    weights = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(classes * dim))
    )
    embeddings = array.array(
        "d", (rng.uniform(-1.0, 1.0) for _ in range(samples * dim))
    )
    labels = [rng.randrange(classes) for _ in range(samples)]
    return weights, embeddings, labels


def make_shards(weights, classes, dim, binds, *, shuffle=None):
    shards = []
    for index, ids in enumerate(binds):
        ids = tuple(sorted(ids))
        rows = array.array("d")
        for class_id in ids:
            rows.extend(weights[class_id * dim : (class_id + 1) * dim])
        shards.append(af.ClassShard(ids, rows, shard_id=f"shard-{index:02d}"))
    if shuffle is not None:
        shuffle.shuffle(shards)
    return shards


def arithmetic_binds(classes, size=4):
    ids = list(range(classes))
    return [ids[index : index + size] for index in range(0, classes, size)]


def max_diff(left, right):
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


class ReferenceAlignmentTests(unittest.TestCase):
    def assert_matches_reference(self, result, reference, tolerance=1e-6):
        self.assertLess(max_diff(result.target_angles, reference.target_angles), tolerance)
        self.assertLess(
            max_diff(result.target_cosines, reference.target_cosines), tolerance
        )
        self.assertLess(
            max_diff(result.target_margin_cosines, reference.target_margin_cosines),
            tolerance,
        )
        self.assertLess(
            max_diff(result.sample_losses, reference.sample_losses), tolerance
        )
        self.assertLess(
            max_diff(result.grad_embeddings, reference.grad_embeddings), tolerance
        )
        self.assertLess(
            max_diff(result.grad_weights, reference.grad_weights), tolerance
        )
        self.assertLess(
            max_diff(result.grad_target_cosines, reference.grad_target_cosines),
            tolerance,
        )

    def test_random_shards_align_with_full_vocabulary(self):
        classes, dim, samples = 23, 9, 19
        weights, embeddings, labels = random_case(classes, dim, samples, seed=11)
        rng = random.Random(12)
        shards = make_shards(
            weights,
            classes,
            dim,
            arithmetic_binds(classes, 5),
            shuffle=rng,
        )
        shards.append(af.ClassShard((), array.array("d"), shard_id="empty"))
        rng.shuffle(shards)
        bank = af.restore_shards(shards, num_classes=classes, dim=dim)
        result = af.ArcFaceTrainer(bank=bank, threads=4)(embeddings, labels)
        reference = af.full_vocab_reference(
            embeddings, labels, weights, num_classes=classes, dim=dim
        )
        self.assert_matches_reference(result, reference)
        self.assertTrue(result.stats.complete_coverage)
        self.assertTrue(result.stats.memory_target_valid)

    def test_decimal_reference_on_mixed_tail_batch(self):
        classes, dim = 9, 4
        weights, embeddings, labels = random_case(classes, dim, 5, seed=21)
        bank = af.restore_shards(
            make_shards(weights, classes, dim, [[0, 1, 2], [3, 4], [5, 6, 7, 8]]),
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank, threads=2)(embeddings, labels)
        reference = af.full_vocab_reference(
            embeddings,
            labels,
            weights,
            num_classes=classes,
            dim=dim,
            high_precision=True,
            precision=70,
        )
        self.assert_matches_reference(result, reference, tolerance=1e-6)

    def test_python_fallback_matches_native(self):
        classes, dim, samples = 13, 6, 10
        weights, embeddings, labels = random_case(classes, dim, samples, seed=22)
        bank = af.restore_shards(
            make_shards(weights, classes, dim, arithmetic_binds(classes, 3)),
            num_classes=classes,
            dim=dim,
        )
        native = af.ArcFaceTrainer(bank=bank, use_native=True, threads=3)
        fallback = af.ArcFaceTrainer(bank=bank, use_native=False, threads=1)
        left = native(embeddings, labels)
        right = fallback(embeddings, labels)
        self.assert_matches_reference(left, right, tolerance=1e-12)


class EdgeCaseTests(unittest.TestCase):
    def test_single_class_batch_has_zero_loss_and_gradient(self):
        classes, dim = 7, 5
        weights, embeddings, labels = random_case(classes, dim, 6, seed=31)
        labels = [4] * 6
        bank = af.restore_shards(
            make_shards(weights, classes, dim, arithmetic_binds(classes, 2)),
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank, threads=2)(embeddings, labels)
        reference = af.full_vocab_reference(
            embeddings, labels, weights, num_classes=classes, dim=dim
        )
        self.assertLess(max_diff(result.sample_losses, reference.sample_losses), 1e-6)
        self.assertEqual(result.class_counts[4], 6)
        self.assertEqual(sum(result.class_counts), 6)

    def test_one_class_vocabulary(self):
        weights = array.array("d", [1.0, 2.0, 3.0])
        embeddings = array.array("d", [2.0, 1.0, -1.0, 3.0, -2.0, 4.0])
        labels = [0, 0]
        result = af.sharded_arcface(
            embeddings,
            labels,
            [af.ClassShard((0,), weights)],
            num_classes=1,
            dim=3,
        )
        self.assertEqual(list(result.sample_losses), [0.0, 0.0])
        self.assertEqual(list(result.grad_weights), [0.0, 0.0, 0.0])
        self.assertEqual(list(result.grad_embeddings), [0.0] * 6)

    def test_empty_batch_is_exact(self):
        weights = array.array("d", [1.0, 0.0, 0.0, 1.0])
        bank = af.restore_shards(
            [af.ClassShard((0, 1), weights)], num_classes=2, dim=2
        )
        result = af.ArcFaceTrainer(bank=bank, threads=2)([], [])
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(list(result.target_angles), [])
        self.assertEqual(list(result.grad_weights), [0.0] * 4)
        self.assertEqual(result.class_counts, (0, 0))

    def test_tail_classes_with_no_batch_samples_stay_in_denominator(self):
        classes, dim = 8, 4
        weights, embeddings, _ = random_case(classes, dim, 4, seed=32)
        labels = [0, 1, 0, 2]
        bank = af.restore_shards(
            make_shards(weights, classes, dim, [[0, 1, 2, 3], [4, 5, 6, 7]]),
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank, threads=2)(embeddings, labels)
        self.assertEqual(result.class_counts[3:], (0, 0, 0, 0, 0))
        reference = af.full_vocab_reference(
            embeddings, labels, weights, num_classes=classes, dim=dim
        )
        self.assertLess(max_diff(result.sample_losses, reference.sample_losses), 1e-6)
        self.assertLess(
            max_diff(result.grad_weights, reference.grad_weights), 1e-6
        )

    def test_duplicate_samples_sum_weight_gradients(self):
        classes, dim = 6, 3
        weights, embeddings, _ = random_case(classes, dim, 2, seed=33)
        embeddings = array.array("d", embeddings[:dim]) * 2
        labels = [2, 2]
        bank = af.restore_shards(
            [af.ClassShard(tuple(range(classes)), weights)],
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank)(embeddings, labels)
        reference = af.full_vocab_reference(
            embeddings, labels, weights, num_classes=classes, dim=dim
        )
        self.assertLess(
            max_diff(result.grad_weights, reference.grad_weights), 1e-6
        )
        self.assertAlmostEqual(
            result.grad_embeddings[0], result.grad_embeddings[dim], places=12
        )

    def test_extreme_aligned_and_opposed_angles(self):
        classes, dim, samples = 8, 6, 10
        weights = array.array("d")
        for class_id in range(classes):
            weights.extend([1.0 if class_id % 2 == 0 else -1.0] * dim)
        embeddings = array.array("d")
        for sample in range(samples):
            embeddings.extend([1.0 if sample % 2 == 0 else -1.0] * dim)
        labels = [sample % classes for sample in range(samples)]
        bank = af.restore_shards(
            make_shards(weights, classes, dim, arithmetic_binds(classes, 3)),
            num_classes=classes,
            dim=dim,
        )
        result = af.ArcFaceTrainer(bank=bank, threads=3)(embeddings, labels)
        reference = af.full_vocab_reference(
            embeddings, labels, weights, num_classes=classes, dim=dim
        )
        self.assertLess(max_diff(result.target_angles, reference.target_angles), 1e-6)
        self.assertLess(
            max_diff(result.grad_embeddings, reference.grad_embeddings), 1e-6
        )
        self.assertLess(
            max_diff(result.grad_weights, reference.grad_weights), 1e-6
        )
