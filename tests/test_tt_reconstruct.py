from __future__ import annotations

import array
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tt_reconstruct import (
    CoreIdentityError,
    ShardFragment,
    ShardOrderError,
    Tensor,
    assemble_sharded_cores,
    contiguous_ranges,
    reconstruct_tt,
    reconstruct_sharded,
    slice_core_into_fragments,
)
from tt_reconstruct.reference import decimal_reference


def make_cores(dims, ranks, seed=1, scale=2.0):
    rng = random.Random(seed)
    cores = []
    for k, dimension in enumerate(dims):
        left = ranks[k]
        right = ranks[k + 1]
        values = [rng.uniform(-scale, scale) for _ in range(left * dimension * right)]
        cores.append(Tensor(array.array("d", values), (left, dimension, right)))
    return cores


def max_abs_diff(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


class CanonicalMathTests(unittest.TestCase):
    def test_handwritten_two_core_contract(self):
        dims = (2, 3)
        ranks = (1, 2, 1)
        core0 = Tensor(array.array("d", [1, 2, 3, 4]), (1, 2, 2))
        core1 = Tensor(
            array.array("d", [5, 6, 7, 8, 9, 10]), (2, 3, 1)
        )
        result = reconstruct_tt(
            [core0, core1], dims, ranks, upstream_grad=Tensor(
                array.array("d", [1] * 6), dims
            ),
            nan_policy="propagate",
        )
        self.assertEqual(list(result.tensor.data), [21, 24, 27, 47, 54, 61])
        self.assertEqual(list(result.gradients[0].tensor.data), [18, 27, 18, 27])
        self.assertEqual(list(result.gradients[1].tensor.data), [4, 4, 4, 6, 6, 6])
        self.assertEqual(
            [g.identity.shape for g in result.gradients],
            [(1, 2, 2), (2, 3, 1)],
        )

    def test_native_matches_decimal_reference(self):
        dims = (2, 3, 1, 2)
        ranks = (1, 2, 2, 1, 1)
        cores = make_cores(dims, ranks, seed=11)
        result = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        reference_out, reference_gradients = decimal_reference(dims, ranks, cores)
        self.assertLess(max_abs_diff(result.tensor.data, reference_out), 1e-12)
        for actual, expected in zip(result.gradients, reference_gradients):
            self.assertLess(max_abs_diff(actual.tensor.data, expected), 1e-11)

    def test_custom_upstream_and_python_fallback(self):
        dims = (3, 2, 2)
        ranks = (1, 2, 3, 1)
        cores = make_cores(dims, ranks, seed=12)
        rng = random.Random(13)
        upstream = Tensor(
            array.array("d", [rng.uniform(-1, 1) for _ in range(12)]), dims
        )
        native = reconstruct_tt(
            cores, dims, ranks, upstream, nan_policy="propagate", use_native=True
        )
        fallback = reconstruct_tt(
            cores, dims, ranks, upstream, nan_policy="propagate", use_native=False
        )
        reference_out, reference_gradients = decimal_reference(
            dims, ranks, cores, upstream
        )
        self.assertLess(max_abs_diff(native.tensor.data, reference_out), 1e-12)
        self.assertLess(
            max_abs_diff(fallback.tensor.data, native.tensor.data), 1e-12
        )
        for native_gradient, fallback_gradient, expected in zip(
            native.gradients, fallback.gradients, reference_gradients
        ):
            self.assertLess(
                max_abs_diff(native_gradient.tensor.data, expected), 1e-11
            )
            self.assertLess(
                max_abs_diff(fallback_gradient.tensor.data, native_gradient.tensor.data),
                1e-10,
            )

    def test_gradient_matches_central_finite_difference(self):
        dims = (2, 2, 2)
        ranks = (1, 2, 2, 1)
        cores = make_cores(dims, ranks, seed=14, scale=0.5)
        upstream = Tensor(array.array("d", [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]), dims)
        result = reconstruct_tt(cores, dims, ranks, upstream, nan_policy="propagate")

        def loss(values_by_core):
            checked = [Tensor(array.array("d", values), core.shape)
                       for core, values in zip(cores, values_by_core)]
            rebuilt = reconstruct_tt(
                checked, dims, ranks, upstream,
                nan_policy="propagate", compute_gradients=False,
            )
            return sum(up * value for up, value in zip(upstream.data, rebuilt.tensor.data))

        epsilon = 1e-6
        for core_index in (0, 2):
            target_core = cores[core_index]
            for flat_index in (0, target_core.size // 2, target_core.size - 1):
                plus = array.array("d", target_core.data)
                minus = array.array("d", target_core.data)
                plus[flat_index] += epsilon
                minus[flat_index] -= epsilon
                values = [list(core.data) for core in cores]
                values[core_index] = list(plus)
                loss_plus = loss(values)
                values[core_index] = list(minus)
                loss_minus = loss(values)
                numerical = (loss_plus - loss_minus) / (2 * epsilon)
                analytic = result.gradients[core_index].tensor.data[flat_index]
                self.assertLess(abs(numerical - analytic), 2e-6)


class ShardOrderTests(unittest.TestCase):
    def _shuffled_all_shards(self, dims, ranks, seed=21):
        cores = make_cores(dims, ranks, seed=seed)
        fragments = []
        rng = random.Random(seed + 1)
        for index, core in enumerate(cores):
            ranges = contiguous_ranges(
                dims[index], workers=max(1, min(4, dims[index]))
            )
            fragments.extend(
                slice_core_into_fragments(
                    core,
                    ranges,
                    core_id=f"core-{index}",
                    dimension_index=index,
                    node_ids=[f"node-{node}" for node in range(4)],
                )
            )
        rng.shuffle(fragments)
        rng.shuffle([fragment.node_id for fragment in fragments])
        return cores, fragments

    def test_nondivisible_shards_recover_identity_and_order(self):
        dims = (5, 7, 3)
        ranks = (1, 2, 3, 1)
        cores, fragments = self._shuffled_all_shards(dims, ranks)
        expected = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        actual = reconstruct_sharded(
            fragments, dimensions=dims, ranks=ranks, nan_policy="propagate"
        )
        self.assertEqual(actual.order.canonical_dimension_order, [0, 1, 2])
        self.assertEqual(
            [identity.shape for identity in actual.identities],
            [(1, 5, 2), (2, 7, 3), (3, 3, 1)],
        )
        self.assertEqual(max_abs_diff(actual.tensor.data, expected.tensor.data), 0.0)
        for actual_gradient, expected_gradient in zip(actual.gradients, expected.gradients):
            self.assertEqual(
                max_abs_diff(actual_gradient.tensor.data, expected_gradient.tensor.data),
                0.0,
            )
        self.assertGreater(len(actual.order.reordered_groups), 0)

    def test_partial_shards_merge_with_base_cores(self):
        dims = (4, 7, 2)
        ranks = (1, 2, 2, 1)
        cores = make_cores(dims, ranks, seed=22)
        fragments = slice_core_into_fragments(
            cores[1],
            contiguous_ranges(7, chunk_size=3),
            core_id="swapped-label",
            dimension_index=1,
            node_ids=["n0", "n1", "n2"],
        )
        random.Random(23).shuffle(fragments)
        actual = reconstruct_sharded(
            fragments,
            dimensions=dims,
            ranks=ranks,
            base_cores=cores,
            nan_policy="propagate",
        )
        expected = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        self.assertEqual(actual.stats["assembly"]["replaced_dimensions"], [1])
        self.assertEqual(max_abs_diff(actual.tensor.data, expected.tensor.data), 0.0)

    def test_empty_tail_fragment_is_retained(self):
        dims = (5, 2)
        ranks = (1, 2, 1)
        cores = make_cores(dims, ranks, seed=24)
        fragments = slice_core_into_fragments(
            cores[0], [(0, 2), (2, 4), (4, 5)],
            core_id="core-0", dimension_index=0,
        )
        fragments.append(ShardFragment(
            fragment_id="empty-tail-worker",
            data=Tensor(array.array("d"), (1, 0, 2)),
            start=4, end=4, dimension_index=0, core_id="core-0",
            node_id="empty-node", sequence=99,
        ))
        random.Random(25).shuffle(fragments)
        assembled, order = assemble_sharded_cores(
            fragments, dims, ranks, require_all_dimensions=False
        )
        self.assertEqual(order.empty_fragments_retained, 1)
        self.assertIn("empty-tail-worker", assembled[0].identity.ordered_fragment_ids)
        actual = reconstruct_sharded(
            fragments, dimensions=dims, ranks=ranks, base_cores=cores,
            nan_policy="propagate",
        )
        expected = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        self.assertEqual(max_abs_diff(actual.tensor.data, expected.tensor.data), 0.0)

    def test_singleton_dimension_keeps_index_and_empty_shards(self):
        dims = (1, 3)
        ranks = (1, 2, 1)
        cores = make_cores(dims, ranks, seed=26)
        fragments = slice_core_into_fragments(
            cores[0], contiguous_ranges(1, workers=3),
            core_id="core-0", dimension_index=0,
        )
        assembled, order = assemble_sharded_cores(
            fragments, dims, ranks, require_all_dimensions=False
        )
        self.assertEqual(assembled[0].identity.shape, (1, 1, 2))
        self.assertEqual(order.singleton_dimensions, [0])
        self.assertEqual(order.empty_fragments_retained, 2)
        actual = reconstruct_sharded(
            fragments, dimensions=dims, ranks=ranks, base_cores=cores,
            nan_policy="propagate",
        )
        self.assertEqual(actual.tensor.shape, (1, 3))
        self.assertEqual(actual.gradients[0].tensor.shape, (1, 1, 2))

    def test_zero_length_dimension_preserves_core_shape(self):
        dims = (2, 0, 3)
        ranks = (1, 2, 2, 1)
        cores = [
            Tensor(array.array("d", [1, 2, 3, 4]), (1, 2, 2)),
            Tensor(array.array("d"), (2, 0, 2)),
            Tensor(array.array("d", [1, 2, 3, 4, 5, 6]), (2, 3, 1)),
        ]
        result = reconstruct_tt(cores, dims, ranks)
        self.assertEqual(result.tensor.shape, (2, 0, 3))
        self.assertEqual(result.tensor.size, 0)
        self.assertEqual([g.tensor.shape for g in result.gradients],
                         [(1, 2, 2), (2, 0, 2), (2, 3, 1)])
        self.assertTrue(all(g.tensor.size == 0 or math.isfinite(x)
                           for g in result.gradients for x in g.tensor.data))

    def test_gap_and_overlap_are_hard_failures(self):
        dims = (5,)
        ranks = (1, 1)
        core = Tensor(array.array("d", [float(i) for i in range(5)]), (1, 5, 1))
        gap = [
            ShardFragment("a", array.array("d", core.data[0:2]), shape=(1, 2, 1),
                          start=0, end=2,
                          dimension_index=0, core_id="c"),
            ShardFragment("b", array.array("d", core.data[3:5]), shape=(1, 2, 1),
                          start=3, end=5,
                          dimension_index=0, core_id="c"),
        ]
        with self.assertRaises(ShardOrderError):
            assemble_sharded_cores(gap, dims, ranks)
        overlap = [
            ShardFragment("a", array.array("d", core.data[0:3]), shape=(1, 3, 1),
                          start=0, end=3,
                          dimension_index=0, core_id="c"),
            ShardFragment("b", array.array("d", core.data[2:5]), shape=(1, 3, 1),
                          start=2, end=5,
                          dimension_index=0, core_id="c"),
        ]
        with self.assertRaises(ShardOrderError):
            assemble_sharded_cores(overlap, dims, ranks)

    def test_duplicate_dimension_identity_fails(self):
        fragments = [
            ShardFragment("a", Tensor(array.array("d", [1]), (1, 1, 1)),
                          start=0, end=1, dimension_index=0, core_id="a"),
            ShardFragment("b", Tensor(array.array("d", [2]), (1, 1, 1)),
                          start=0, end=1, dimension_index=0, core_id="b"),
        ]
        with self.assertRaises(CoreIdentityError):
            assemble_sharded_cores(fragments, (1,), (1, 1))


class RobustnessTests(unittest.TestCase):
    def test_large_amplitude_matches_high_precision(self):
        dims = (3, 2, 2)
        ranks = (1, 2, 2, 1)
        cores = make_cores(dims, ranks, seed=31, scale=1e12)
        result = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        output, gradients = decimal_reference(dims, ranks, cores, precision=80)
        output_scale = max(abs(value) for value in output) or 1.0
        self.assertLess(max_abs_diff(result.tensor.data, output) / output_scale, 1e-10)
        for actual, expected in zip(result.gradients, gradients):
            scale = max(abs(value) for value in expected) or 1.0
            self.assertLess(max_abs_diff(actual.tensor.data, expected) / scale, 1e-10)

    def test_low_rank_fragment(self):
        dims = (8, 8, 8)
        ranks = (1, 1, 1, 1)
        cores = make_cores(dims, ranks, seed=32, scale=0.7)
        result = reconstruct_tt(cores, dims, ranks)
        reference = reconstruct_tt(cores, dims, ranks, use_native=False)
        self.assertEqual(max_abs_diff(result.tensor.data, reference.tensor.data), 0.0)
        self.assertEqual(result.tensor.shape, (8, 8, 8))

    def test_nan_isolated_from_other_core_gradients_by_default(self):
        dims = (3, 3, 2)
        ranks = (1, 2, 2, 1)
        cores = make_cores(dims, ranks, seed=33)
        bad = cores[1].clone()
        bad.data[0] = float("nan")
        result = reconstruct_tt([cores[0], bad, cores[2]], dims, ranks)
        self.assertEqual(result.cores[1].finite_report["nan_count"], 1)
        self.assertTrue(all(math.isfinite(value) for value in result.tensor.data))
        self.assertTrue(all(
            math.isfinite(value) for gradient in result.gradients
            for value in gradient.tensor.data
        ))
        propagated = reconstruct_tt(
            [cores[0], bad, cores[2]], dims, ranks, nan_policy="propagate"
        )
        self.assertTrue(any(math.isnan(value) for value in propagated.tensor.data))

    def test_memory_scratch_is_small_for_large_output(self):
        dims = (100, 100, 20)
        ranks = (1, 4, 4, 1)
        cores = make_cores(dims, ranks, seed=34)
        result = reconstruct_tt(cores, dims, ranks)
        self.assertEqual(result.tensor.size, 200_000)
        self.assertLess(result.stats["auxiliary_ratio_to_output"], 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
