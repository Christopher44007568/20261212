"""Correctness tests: the tracker must match the exact sorted reference."""

import random
import unittest

from gini_concentration import GiniConcentration, reference_result


def run_sharded(records, shard_size):
    tracker = GiniConcentration()
    for i in range(0, len(records), shard_size):
        tracker.add_shard(records[i:i + shard_size])
    return tracker.result()


def assert_matches_reference(testcase, records, shard_sizes=(1, 7, 1000)):
    expected = reference_result(records)
    for size in shard_sizes:
        got = run_sharded(records, size)
        testcase.assertEqual(got["status"], expected["status"])
        testcase.assertEqual(got["n"], expected["n"])
        testcase.assertEqual(got["sort_boundary"], expected["sort_boundary"])
        testcase.assertEqual(got["tail_identity"], expected["tail_identity"])
        if expected["coefficient"] is None:
            testcase.assertIsNone(got["coefficient"])
        else:
            testcase.assertAlmostEqual(
                got["coefficient"], expected["coefficient"], places=12)
    return expected


class EdgeCaseTests(unittest.TestCase):
    def test_empty_sample_is_not_all_zero(self):
        empty = GiniConcentration().result()
        self.assertEqual(empty["status"], "empty")
        self.assertIsNone(empty["coefficient"])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["sort_boundary"])
        self.assertEqual(empty["tail_identity"], [])

        zeros = run_sharded([0.0, 0.0, 0.0], 1)
        self.assertEqual(zeros["status"], "all_zero")
        self.assertEqual(zeros["coefficient"], 0.0)
        self.assertNotEqual(empty["status"], zeros["status"])
        self.assertNotEqual(empty["coefficient"], zeros["coefficient"])

    def test_all_zero(self):
        assert_matches_reference(self, [0.0] * 50)

    def test_single_positive_value(self):
        expected = assert_matches_reference(self, [("only", 42.0)])
        self.assertEqual(expected["coefficient"], 0.0)
        self.assertEqual(expected["sort_boundary"], {"lower": 42.0, "upper": 42.0})
        self.assertEqual(expected["tail_identity"], ["only"])

    def test_many_duplicate_values(self):
        rng = random.Random(7)
        records = [rng.choice([1.0, 2.0, 2.0, 2.0, 5.0]) for _ in range(5000)]
        assert_matches_reference(self, records)

    def test_negative_inputs_are_flagged_and_kept(self):
        records = [-5.0, -1.0, 2.0, 9.0]
        expected = assert_matches_reference(self, records)
        self.assertEqual(expected["status"], "negative_input")
        # Negatives participate in the exact computation: dropping them
        # would give a different coefficient and boundary.
        self.assertEqual(expected["sort_boundary"]["lower"], -5.0)
        kept = reference_result([2.0, 9.0])
        self.assertNotEqual(expected["coefficient"], kept["coefficient"])

    def test_signed_values_summing_to_zero(self):
        expected = assert_matches_reference(self, [-3.0, 1.0, 2.0])
        self.assertEqual(expected["status"], "negative_input")
        self.assertIsNone(expected["coefficient"])

    def test_sustained_sharding_matches_single_pass(self):
        rng = random.Random(11)
        records = [rng.expovariate(0.5) for _ in range(20000)]
        expected = reference_result(records)
        tracker = GiniConcentration()
        for shard in range(200):  # many small sustained shards
            tracker.add_shard(records[shard * 100:(shard + 1) * 100])
        got = tracker.result()
        self.assertEqual(got["sort_boundary"], expected["sort_boundary"])
        self.assertEqual(got["tail_identity"], expected["tail_identity"])
        self.assertAlmostEqual(got["coefficient"], expected["coefficient"],
                               places=12)

    def test_uniform_positive_scaling_is_invariant(self):
        rng = random.Random(3)
        records = [rng.lognormvariate(0.0, 1.5) for _ in range(5000)]
        base = run_sharded(records, 64)
        for factor in (1e-6, 0.5, 3.25, 1e6):
            scaled = run_sharded([x * factor for x in records], 64)
            self.assertAlmostEqual(scaled["coefficient"], base["coefficient"],
                                   places=12)
            self.assertEqual(scaled["status"], base["status"])

    def test_same_coefficient_different_boundary_still_differs(self):
        # [1, 2] and [2, 4] share the coefficient 1/6 but have different
        # sort boundaries; a result is only correct with its own boundary.
        a = run_sharded([1.0, 2.0], 1)
        b = run_sharded([2.0, 4.0], 1)
        self.assertAlmostEqual(a["coefficient"], b["coefficient"], places=15)
        self.assertNotEqual(a["sort_boundary"], b["sort_boundary"])
        self.assertEqual(a["sort_boundary"], {"lower": 1.0, "upper": 2.0})
        self.assertEqual(b["sort_boundary"], {"lower": 2.0, "upper": 4.0})

    def test_tail_identity_tracks_top_objects(self):
        records = [("a", 1.0), ("b", 9.0), ("c", 3.0), ("d", 9.0)]
        expected = assert_matches_reference(self, records)
        self.assertEqual(expected["tail_identity"], ["b", "d"])

    def test_state_grows_with_distinct_values_not_records(self):
        tracker = GiniConcentration()
        tracker.add_shard([1.0] * 100000)
        self.assertEqual(tracker.distinct_values, 1)
        tracker.add_shard([float(i) for i in range(1000)])
        self.assertEqual(tracker.distinct_values, 1000)  # 1.0 already seen
        self.assertEqual(tracker.result()["n"], 101000)


class RandomizedReferenceTests(unittest.TestCase):
    def test_matches_exact_reference_across_distributions(self):
        rng = random.Random(20261212)
        distributions = [
            lambda: rng.expovariate(1.0),
            lambda: float(rng.randint(0, 5)),
            lambda: rng.gauss(0.0, 10.0),          # includes negatives
            lambda: 0.0,
            lambda: rng.choice([1e-9, 1.0, 1e9]),  # wide magnitude spread
        ]
        for dist in distributions:
            for n in (1, 2, 3, 17, 500):
                records = [dist() for _ in range(n)]
                assert_matches_reference(self, records, shard_sizes=(1, 13))

    def test_tagged_records_match_reference(self):
        rng = random.Random(99)
        records = [("obj-%d" % rng.randint(0, 300), rng.paretovariate(1.5))
                   for _ in range(4000)]
        assert_matches_reference(self, records, shard_sizes=(1, 128))


if __name__ == "__main__":
    unittest.main()
