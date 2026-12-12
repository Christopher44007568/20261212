import random
import time
import unittest

from kde_dist import DistributionState, aggregate, merge
from kde_dist.core import STATE_BUDGET_RATIO

#: Hard requirement: at least 500k support points per second.
MIN_POINTS_PER_SECOND = 500_000


class ThroughputTest(unittest.TestCase):
    def test_pipeline_throughput(self):
        random.seed(99)
        n = 1_000_000
        pts = [random.uniform(-100, 100) for _ in range(n)]
        wts = [random.random() + 0.01 for _ in range(n)]

        start = time.perf_counter()
        shards = [DistributionState(pts[i::8], wts[i::8]) for i in range(8)]
        state = merge(*shards)
        result = aggregate(state, [0.0, 50.0], 0.7)
        elapsed = time.perf_counter() - start

        rate = n / elapsed
        self.assertGreaterEqual(
            rate,
            MIN_POINTS_PER_SECOND,
            f"throughput {rate:,.0f} pts/s below "
            f"{MIN_POINTS_PER_SECOND:,} pts/s",
        )
        # Sanity of the timed pipeline: nothing was dropped to go faster.
        self.assertEqual(state.support_size, n)
        self.assertAlmostEqual(
            result.total_mass, sum(wts), delta=abs(sum(wts)) * 1e-12
        )

    def test_merge_only_throughput(self):
        random.seed(100)
        n = 1_000_000
        pts = [random.uniform(-50, 50) for _ in range(n)]
        wts = [random.random() for _ in range(n)]
        shards = [DistributionState(pts[i::16], wts[i::16]) for i in range(16)]
        start = time.perf_counter()
        state = merge(*shards)
        state.support_size  # force deferred compaction into the timing
        elapsed = time.perf_counter() - start
        self.assertGreaterEqual(
            n / elapsed, MIN_POINTS_PER_SECOND,
            f"merge throughput {n / elapsed:,.0f} pts/s too low",
        )


class StateBudgetTest(unittest.TestCase):
    def test_state_below_1_3x_active_support(self):
        random.seed(101)
        n = 200_000
        pts = [random.uniform(-10, 10) for _ in range(n)]
        wts = [random.random() + 0.1 for _ in range(n)]
        state = merge(
            *[DistributionState(pts[i::4], wts[i::4]) for i in range(4)]
        )
        self.assertLessEqual(state.state_bytes(), state.state_budget_bytes())
        ratio = state.state_bytes() / (16 * state.support_size)
        self.assertLessEqual(ratio, STATE_BUDGET_RATIO)

    def test_duplicates_do_not_inflate_state(self):
        pts = [1.0] * 50_000 + [2.0] * 50_000
        wts = [1.0] * 100_000
        state = DistributionState(pts, wts)
        self.assertEqual(state.support_size, 2)
        self.assertLessEqual(state.state_bytes(), state.state_budget_bytes())


if __name__ == "__main__":
    unittest.main()
