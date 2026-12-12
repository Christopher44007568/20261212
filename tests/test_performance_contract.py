import unittest

from dcor_audit.benchmark import run_benchmark


class PerformanceContractTests(unittest.TestCase):
    def test_small_benchmark_exceeds_300k_pairs_per_second(self):
        report = run_benchmark(n=512, x_dim=8, y_dim=4, repeats=3, warmup=1, threads=1)
        self.assertGreaterEqual(
            report["kernel"]["median_pairs_per_second"],
            report["required_pairs_per_second"],
        )
        self.assertLess(
            report["end_to_end"]["workspace_ratio_to_n_squared"],
            report["workspace_ratio_limit"],
        )
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
