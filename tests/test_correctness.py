import math
import random
import unittest

from kde_dist import (
    DistributionState,
    StaleVersionError,
    aggregate,
    merge,
    recover,
    restore,
    snapshot,
)
from kde_dist.reference import batch_reference


def sharded(points, weights, k, version=1):
    return [
        DistributionState(points[i::k], weights[i::k], version=version)
        for i in range(k)
    ]


class EdgeCaseTest(unittest.TestCase):
    def test_empty_distribution(self):
        r = aggregate(DistributionState.empty(), [0.0, 1.5], 0.7)
        self.assertEqual(r.log_density, [-math.inf, -math.inf])
        self.assertEqual(r.total_mass, 0.0)
        self.assertEqual(r.normalized_mass, 0.0)
        self.assertEqual(r.bandwidth_gradient, [0.0, 0.0])
        self.assertEqual(r.active_kernel_ids, [(), ()])
        ref = batch_reference([], [], [0.0, 1.5], 0.7)
        self.assertEqual(r.log_density, ref["log_density"])

    def test_zero_weights_are_inert(self):
        pts = [0.0, 1.0, 2.0, 3.0]
        wts = [1.0, 0.0, 2.0, 0.0]
        qs = [0.5, 1.5]
        st = DistributionState(pts, wts)
        self.assertEqual(list(st.points), [0.0, 2.0])
        r = aggregate(st, qs, 0.3)
        ref = batch_reference(pts, wts, qs, 0.3)
        for got, want in zip(r.log_density, ref["log_density"]):
            self.assertAlmostEqual(got, want, places=12)
        for got, want in zip(r.bandwidth_gradient, ref["bandwidth_gradient"]):
            self.assertAlmostEqual(got, want, places=10)
        self.assertEqual(r.total_mass, ref["total_mass"])

    def test_duplicate_support_merges_weights(self):
        pts = [1.0, 1.0, 1.0, 2.0, 2.0]
        wts = [0.1, 0.2, 0.3, 1.0, 0.5]
        st = DistributionState(pts, wts)
        self.assertEqual(list(st.points), [1.0, 2.0])
        self.assertEqual(list(st.weights), [math.fsum([0.1, 0.2, 0.3]), 1.5])
        r = aggregate(st, [1.0, 1.5], 0.25)
        ref = batch_reference(pts, wts, [1.0, 1.5], 0.25)
        for got, want in zip(r.log_density, ref["log_density"]):
            self.assertAlmostEqual(got, want, places=12)

    def test_extreme_scales_match_reference(self):
        pts = [-1e6, -1e-6, 0.0, 1e-6, 1e6]
        wts = [1e-200, 2.0, 1e200, 3.0, 1e-200]
        qs = [0.0, 1e6, -1e6]
        for h in (1e-9, 1.0, 1e9):
            st = DistributionState(pts, wts)
            r = aggregate(st, qs, h)
            ref = batch_reference(pts, wts, qs, h)
            for got, want in zip(r.log_density, ref["log_density"]):
                self.assertTrue(math.isfinite(got))
                self.assertAlmostEqual(got, want, delta=1e-8)
            for got, want in zip(r.bandwidth_gradient, ref["bandwidth_gradient"]):
                self.assertTrue(math.isfinite(got))
                self.assertAlmostEqual(got, want, delta=1e-6)
            self.assertEqual(r.total_mass, ref["total_mass"])

    def test_subnormal_bandwidth_keeps_exact_hits(self):
        st = DistributionState([0.0, 10.0], [1.0, 1.0])
        r = aggregate(st, [0.0, 10.0], 1e-320)
        # Exact hits stay finite; the far kernel degrades to -inf, not NaN.
        self.assertTrue(all(math.isfinite(v) for v in r.log_density))
        self.assertAlmostEqual(r.bandwidth_gradient[0], -1.0, places=12)
        self.assertEqual(r.active_kernel_ids[0], (0.0,))
        self.assertEqual(r.active_kernel_ids[1], (10.0,))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            DistributionState([0.0], [-1.0])
        with self.assertRaises(ValueError):
            DistributionState([math.inf], [1.0])
        with self.assertRaises(ValueError):
            DistributionState([0.0, 1.0], [1.0])
        st = DistributionState([0.0], [1.0])
        for bad_h in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                aggregate(st, [0.0], bad_h)
        with self.assertRaises(ValueError):
            aggregate(st, [math.nan], 1.0)


class TailIdentityTest(unittest.TestCase):
    def test_tail_kernel_survives_tiny_bandwidth(self):
        # Naive summation underflows to 0/-inf here; log-space must not.
        pts = [0.0, 100.0]
        wts = [1.0, 1e-6]
        st = DistributionState(pts, wts)
        r = aggregate(st, [100.0], 1e-3)
        self.assertTrue(math.isfinite(r.log_density[0]))
        self.assertAlmostEqual(r.bandwidth_gradient[0], -1.0, places=9)
        self.assertEqual(r.active_kernel_ids[0], (100.0,))
        ref = batch_reference(pts, wts, [100.0], 1e-3)
        self.assertAlmostEqual(r.log_density[0], ref["log_density"][0], places=9)

    def test_tail_identity_listed_beside_dominant_kernel(self):
        # Tail kernel at 2.0: posterior ~1e-8 * e^-8 ~ 3e-12, far below the
        # dominant kernel yet above the 1e-15 annotation threshold.
        pts = [0.0, 2.0]
        wts = [1.0, 1e-8]
        st = DistributionState(pts, wts)
        r = aggregate(st, [0.0], 0.5)
        # the tail kernel identity must be reported, not dropped.
        self.assertEqual(r.active_kernel_ids[0], (0.0, 2.0))
        ref = batch_reference(pts, wts, [0.0], 0.5)
        self.assertEqual(r.active_kernel_ids[0], ref["active_kernel_ids"][0])
        self.assertAlmostEqual(
            r.bandwidth_gradient[0], ref["bandwidth_gradient"][0], places=10
        )

    def test_gradient_finite_difference(self):
        random.seed(11)
        pts = [random.uniform(-3, 3) for _ in range(60)]
        wts = [random.random() + 1e-3 for _ in range(60)]
        st = DistributionState(pts, wts)
        for q, h in ((0.3, 0.4), (-1.2, 2.0)):
            g = aggregate(st, [q], h).bandwidth_gradient[0]
            eps = 1e-6
            lp = aggregate(st, [q], h * (1 + eps)).log_density[0]
            lm = aggregate(st, [q], h * (1 - eps)).log_density[0]
            fd = (lp - lm) / (2 * eps)
            self.assertAlmostEqual(g, fd, places=4)


class MergeOrderTest(unittest.TestCase):
    def setUp(self):
        random.seed(23)
        self.pts = [random.uniform(-50, 50) for _ in range(4000)]
        self.wts = [random.random() + 0.01 for _ in range(4000)]
        # inject duplicates and zeros
        self.pts += [1.25] * 7 + [-3.5] * 3
        self.wts += [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.0, 0.0, 0.0]

    def test_out_of_order_merge_is_identical(self):
        shards = sharded(self.pts, self.wts, 8)
        forward = merge(*shards)
        reverse = merge(*reversed(shards))
        random.shuffle(shards)
        shuffled = merge(*shards)
        for other in (reverse, shuffled):
            self.assertEqual(
                sorted(zip(forward.points, forward.weights)),
                sorted(zip(other.points, other.weights)),
            )
        r1 = aggregate(forward, [0.0, 10.0], 0.8)
        r2 = aggregate(shuffled, [0.0, 10.0], 0.8)
        self.assertEqual(r1.log_density, r2.log_density)
        self.assertEqual(r1.bandwidth_gradient, r2.bandwidth_gradient)
        self.assertEqual(r1.total_mass, r2.total_mass)

    def test_incremental_merge_matches_batch(self):
        shards = sharded(self.pts, self.wts, 8)
        acc = shards[0]
        for s in shards[1:]:
            acc = merge(acc, s)
        one_shot = merge(*shards)
        self.assertEqual(
            sorted(zip(acc.points, acc.weights)),
            sorted(zip(one_shot.points, one_shot.weights)),
        )

    def test_distributed_matches_high_precision_batch(self):
        shards = sharded(self.pts, self.wts, 6)
        st = merge(shards[4], shards[1], shards[5], shards[0], shards[3], shards[2])
        qs = [-20.0, 0.0, 25.0]
        for h in (0.05, 1.0, 30.0):
            r = aggregate(st, qs, h)
            ref = batch_reference(self.pts, self.wts, qs, h)
            for got, want in zip(r.log_density, ref["log_density"]):
                self.assertAlmostEqual(got, want, places=9)
            for got, want in zip(r.bandwidth_gradient, ref["bandwidth_gradient"]):
                self.assertAlmostEqual(got, want, places=7)
            self.assertAlmostEqual(r.total_mass, ref["total_mass"], places=9)
            for got, want in zip(r.active_kernel_ids, ref["active_kernel_ids"]):
                self.assertEqual(got, want)


class MassConservationTest(unittest.TestCase):
    def test_mass_invariant_to_bandwidth_and_sharding(self):
        random.seed(31)
        pts = [random.uniform(-10, 10) for _ in range(1500)]
        wts = [random.random() for _ in range(1500)]
        masses = set()
        for k in (1, 3, 16):
            st = merge(*sharded(pts, wts, k))
            for h in (1e-4, 0.5, 1e6):
                r = aggregate(st, [0.0], h)
                masses.add(r.total_mass)
                self.assertEqual(r.normalized_mass, 1.0)
        self.assertEqual(len(masses), 1)
        self.assertEqual(masses.pop(), math.fsum(wts))


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        pts = [random.uniform(-5, 5) for _ in range(500)]
        wts = [random.random() + 0.1 for _ in range(500)]
        self.state = merge(*sharded(pts, wts, 5))

    def test_snapshot_roundtrip_is_exact(self):
        snap = snapshot(self.state)
        back = restore(snap)
        self.assertEqual(list(back.points), list(self.state.points))
        self.assertEqual(list(back.weights), list(self.state.weights))
        self.assertEqual(back.version, self.state.version)
        r1 = aggregate(self.state, [0.0], 0.6)
        r2 = aggregate(back, [0.0], 0.6)
        self.assertEqual(r1.log_density, r2.log_density)
        self.assertEqual(r1.bandwidth_gradient, r2.bandwidth_gradient)
        self.assertEqual(r1.active_kernel_ids, r2.active_kernel_ids)

    def test_recover_accepts_fresh_snapshot(self):
        snap = snapshot(self.state)
        self.assertIsNotNone(recover(snap, current=None))
        same = recover(snap, current=self.state)
        self.assertEqual(same.version, self.state.version)

    def test_recover_rejects_stale_snapshot(self):
        stale = snapshot(self.state)
        newer = merge(self.state, DistributionState([9.0], [1.0]))
        self.assertGreater(newer.version, self.state.version)
        with self.assertRaises(StaleVersionError):
            recover(stale, current=newer)

    def test_stale_result_cannot_cover_new_distribution(self):
        r_old = aggregate(self.state, [0.0], 0.6)
        newer = merge(self.state, DistributionState([9.0], [1.0]))
        with self.assertRaises(StaleVersionError):
            r_old.ensure_fresh(newer)
        r_new = aggregate(newer, [0.0], 0.6)
        r_new.ensure_fresh(newer)  # must not raise

    def test_version_grows_monotonically(self):
        a = DistributionState([0.0], [1.0])
        b = merge(a, DistributionState([1.0], [1.0]))
        c = merge(b, a)
        self.assertEqual(a.version, 1)
        self.assertEqual(b.version, 2)
        self.assertEqual(c.version, 3)


if __name__ == "__main__":
    unittest.main()
