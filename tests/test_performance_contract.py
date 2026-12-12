from __future__ import annotations

import unittest
from pathlib import Path

import benchmark


class PerformanceContractTest(unittest.TestCase):
    def test_rating_throughput_meets_800k_gate(self) -> None:
        report = benchmark.run_benchmark(
            questionnaire_count=20_000,
            item_count=20,
            duplicate_count=1_000,
            iterations=1,
            threshold_ratings_per_second=800_000,
        )
        self.assertGreaterEqual(
            report["slowest_throughput_ratings_per_second"],
            800_000,
            msg=str(report["throughput_ratings_per_second_each"]),
        )
        self.assertEqual(report["pair_accumulator_count"], 190)
        self.assertEqual(
            report["identity_checks"],
            report["rating_cells_processed"],
        )
        self.assertEqual(
            report["version_checks"],
            report["rating_cells_processed"],
        )


if __name__ == "__main__":
    unittest.main()
