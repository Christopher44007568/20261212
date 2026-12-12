from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cross_lag_audit import (
    LagScanSession,
    reference_lag_scan,
    select_reference_best,
    scan_lags,
)

ROOT = Path(__file__).resolve().parents[1]


def coefficient_close(actual: float | None, expected: float | None, tolerance: float = 1e-10) -> bool:
    if expected is None:
        return actual is None
    if actual is None or not math.isfinite(actual):
        return False
    return abs(actual - expected) <= tolerance


class HandComputedTests(unittest.TestCase):
    def test_index_lag_uses_independent_overlap(self) -> None:
        x = [0, 1, 4, 9, 16, 25]
        y = [0, 0, 0, 1, 4, 9]  # y[k] aligns with x[k - 2]
        report = scan_lags(x, y, lag_min=-2, lag_max=5, backend="native")

        by_lag = {item.lag: item for item in report.lags}
        self.assertEqual(by_lag[2].effective_overlap_count, 4)
        self.assertAlmostEqual(by_lag[2].coefficient, 1.0, places=12)
        self.assertEqual(by_lag[2].sample_range["left"]["index_start"], 0)
        self.assertEqual(by_lag[2].sample_range["left"]["index_end"], 3)
        self.assertEqual(by_lag[2].sample_range["right"]["index_start"], 2)
        self.assertEqual(by_lag[2].sample_range["right"]["index_end"], 5)
        self.assertEqual(report.best_lag, 2)
        self.assertEqual(report.best_confidence_status, "high" if by_lag[2].effective_overlap_count >= 8 else "low")

        self.assertEqual(by_lag[5].effective_overlap_count, 1)
        self.assertIsNone(by_lag[5].coefficient)
        self.assertEqual(by_lag[5].state, "single_overlap")

    def test_timestamp_scale_uses_common_tick_identity(self) -> None:
        times_x = list(range(20))
        values_x = [i * i for i in range(20)]
        times_y = [2 * i for i in range(10)]
        values_y = [values_x[t - 4] if t >= 4 else 0 for t in times_y]

        report = scan_lags(
            {"times": times_x, "values": values_x},
            {"times": times_y, "values": values_y},
            lag_min=-8,
            lag_max=12,
            tick_seconds=1,
            backend="native",
        )
        item = report.get(4)
        assert item is not None
        self.assertEqual(item.effective_overlap_count, 8)
        self.assertAlmostEqual(item.coefficient, 1.0, places=12)
        self.assertEqual(item.lag_seconds, 4.0)
        self.assertEqual(item.sample_range["left"]["time_tick_start"], 0)
        self.assertEqual(item.sample_range["right"]["time_tick_start"], 4)
        self.assertEqual(report.best_lag, 4)
        self.assertEqual(report.time_mode, "timestamp")
        self.assertEqual(report.verification["left_median_positive_delta_seconds"], 1.0)
        self.assertEqual(report.verification["right_median_positive_delta_seconds"], 2.0)

    def test_empty_single_and_constant_columns(self) -> None:
        empty = scan_lags([], [], lag_min=-2, lag_max=2)
        self.assertEqual([item.lag for item in empty.lags], [-2, -1, 0, 1, 2])
        self.assertTrue(all(item.effective_overlap_count == 0 for item in empty.lags))
        self.assertTrue(all(item.coefficient is None for item in empty.lags))
        self.assertIsNone(empty.best_lag)
        self.assertEqual(empty.status, "empty_input")
        json.dumps(empty.to_dict(), allow_nan=False)

        single = scan_lags([1.0], [2.0], lag_min=-1, lag_max=1)
        zero = single.get(0)
        assert zero is not None
        self.assertEqual(zero.effective_overlap_count, 1)
        self.assertIsNone(zero.coefficient)
        self.assertEqual(zero.state, "single_overlap")
        self.assertIsNone(single.best_lag)

        constant_left = scan_lags([3.0, 3.0, 3.0], [1.0, 2.0, 3.0], max_lag=1)
        self.assertTrue(all(item.coefficient is None for item in constant_left.lags))
        self.assertIn("constant_left", {item.state for item in constant_left.lags})
        self.assertIsNone(constant_left.best_lag)

        constant_both = scan_lags([5.0, 5.0], [7.0, 7.0], max_lag=0)
        self.assertEqual(constant_both.get(0).state, "constant_left")

    def test_repeated_time_points_have_deterministic_policies(self) -> None:
        left = {"times": [0, 0, 1], "values": [1.0, 2.0, 3.0]}
        right = {"times": [0, 0, 1], "values": [10.0, 20.0, 30.0]}
        ordered = scan_lags(left, right, max_lag=0, duplicate_policy="ordered_occurrence")
        self.assertEqual(ordered.get(0).effective_overlap_count, 3)
        self.assertAlmostEqual(ordered.get(0).coefficient, 1.0, places=12)

        cartesian = scan_lags(left, right, max_lag=0, duplicate_policy="cartesian")
        self.assertEqual(cartesian.get(0).effective_overlap_count, 5)
        self.assertAlmostEqual(cartesian.get(0).coefficient, 9.0 / 14.0, places=12)

        session = LagScanSession(max_lag=0, duplicate_policy="ordered_occurrence")
        session.add_shard(
            {"times": [0, 0], "values": [1.0, 2.0]},
            {"times": [0, 0], "values": [10.0, 20.0]},
            shard_id="10",
        )
        session.add_shard(
            {"times": [1], "values": [3.0]},
            {"times": [1], "values": [30.0]},
            shard_id="0",
        )
        merged = session.finish()
        self.assertEqual(merged.get(0).effective_overlap_count, 3)
        self.assertAlmostEqual(merged.get(0).coefficient, 1.0, places=12)


class ReferenceParityTests(unittest.TestCase):
    def test_random_cases_match_high_precision_reference(self) -> None:
        rng = random.Random(20261212)
        for case_index in range(90):
            kind = case_index % 4
            nx = rng.randint(0, 55)
            ny = rng.randint(0, 55)
            lag_min = rng.randint(-10, -1)
            lag_max = rng.randint(0, 12)

            if kind == 0:
                left = [rng.uniform(-100, 100) for _ in range(nx)]
                right = [rng.uniform(-100, 100) for _ in range(ny)]
                options = {"alignment": "index"}
            elif kind == 1:
                left = {"times": list(range(nx)), "values": [rng.uniform(-10, 10) for _ in range(nx)]}
                right = {"times": [3 * j for j in range(ny)], "values": [rng.uniform(-10, 10) for _ in range(ny)]}
                options = {"alignment": "time", "tick_seconds": 1}
            elif kind == 2:
                left = {
                    "times": [round(0.1 * i, 1) for i in range(nx)],
                    "values": [rng.choice([-1e9, -1.0, 0.0, 1.0, 1e9, rng.uniform(-5, 5)]) for _ in range(nx)],
                }
                right = {
                    "times": [round(0.5 * j, 1) for j in range(ny)],
                    "values": [rng.choice([-1e9, -1.0, 0.0, 1.0, 1e9, rng.uniform(-5, 5)]) for _ in range(ny)],
                }
                options = {"alignment": "time", "tick_seconds": "0.1"}
            else:
                times_x = [rng.choice([0, 0, 1, 2, 2, 3]) for _ in range(nx)]
                times_y = [rng.choice([0, 0, 1, 2, 3, 3]) for _ in range(ny)]
                left = {"times": times_x, "values": [rng.uniform(-4, 4) for _ in range(nx)]}
                right = {"times": times_y, "values": [rng.uniform(-4, 4) for _ in range(ny)]}
                options = {"alignment": "time", "tick_seconds": 1, "duplicate_policy": "cartesian"}

            common = dict(lag_min=lag_min, lag_max=lag_max, **options)
            native = scan_lags(left, right, backend="native", **common)
            python = scan_lags(left, right, backend="python", **common)
            reference = reference_lag_scan(left, right, **common)

            self.assertEqual(len(native.lags), len(reference), case_index)
            self.assertEqual(len(python.lags), len(reference), case_index)
            for native_item, python_item, ref in zip(native.lags, python.lags, reference):
                self.assertEqual(native_item.lag, ref.lag)
                self.assertEqual(native_item.effective_overlap_count, ref.overlap_count, (case_index, ref.lag))
                self.assertEqual(python_item.effective_overlap_count, ref.overlap_count)
                self.assertEqual(native_item.state, ref.state)
                self.assertTrue(
                    coefficient_close(native_item.coefficient, ref.coefficient_float, 2e-9),
                    (case_index, ref.lag, native_item.coefficient, ref.coefficient_float),
                )
                self.assertTrue(
                    coefficient_close(python_item.coefficient, ref.coefficient_float, 1e-12),
                    (case_index, ref.lag, python_item.coefficient, ref.coefficient_float),
                )

            evaluable_ref = [item for item in reference if item.state == "ok"]
            if evaluable_ref:
                expected_best = select_reference_best(reference).lag
                self.assertEqual(native.best_lag, expected_best, case_index)
                self.assertEqual(python.best_lag, expected_best, case_index)
            else:
                self.assertIsNone(native.best_lag)


class InvariantAndBoundsTests(unittest.TestCase):
    def test_uniform_scale_and_shift_preserve_order_and_counts(self) -> None:
        rng = random.Random(710071)
        x = [rng.uniform(-20, 20) for _ in range(180)]
        y = [x[(i + 7) % len(x)] + rng.uniform(-0.05, 0.05) for i in range(180)]
        baseline = scan_lags(x, y, lag_min=-20, lag_max=20, backend="native")

        # Moderate affine changes exercise Pearson's centering and sign handling.
        for scale_x, scale_y, shift_x, shift_y in [
            (2.5, -4.0, 1000.0, -500.0),
            (-7.0, 3.0, -100.0, 250.0),
            (1.0, 1.0, 1e6, -1e6),
        ]:
            scaled_x = [value * scale_x + shift_x for value in x]
            scaled_y = [value * scale_y + shift_y for value in y]
            scaled = scan_lags(scaled_x, scaled_y, lag_min=-20, lag_max=20, backend="native")
            self.assertEqual(scaled.best_lag, baseline.best_lag)
            for old, new in zip(baseline.lags, scaled.lags):
                self.assertEqual(old.effective_overlap_count, new.effective_overlap_count)
                if old.coefficient is None:
                    self.assertIsNone(new.coefficient)
                else:
                    self.assertAlmostEqual(abs(new.coefficient), abs(old.coefficient), places=10)

        # Extreme positive and negative uniform scales without destructive
        # post-scale offsets must preserve the complete lag ranking.
        for scale_x, scale_y in [(1e-12, 1e9), (1e12, 1e-9), (-1e12, 1e12)]:
            scaled = scan_lags(
                [value * scale_x for value in x],
                [value * scale_y for value in y],
                lag_min=-20,
                lag_max=20,
                backend="native",
            )
            self.assertEqual(scaled.best_lag, baseline.best_lag)
            baseline_ranking = [item.lag for item in sorted(
                baseline.lags,
                key=lambda item: abs(item.coefficient or 0.0),
                reverse=True,
            )]
            scaled_ranking = [item.lag for item in sorted(
                scaled.lags,
                key=lambda item: abs(item.coefficient or 0.0),
                reverse=True,
            )]
            self.assertEqual(scaled_ranking[:5], baseline_ranking[:5])
            for old, new in zip(baseline.lags, scaled.lags):
                self.assertEqual(old.effective_overlap_count, new.effective_overlap_count)
                if old.coefficient is not None and new.coefficient is not None:
                    self.assertLess(abs(abs(new.coefficient) - abs(old.coefficient)), 2e-9)

    def test_long_lag_does_not_borrow_short_denominator(self) -> None:
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [10.0, 20.0, 30.0]
        report = scan_lags(x, y, lag_min=-10, lag_max=10, backend="python")

        def expected_count(lag: int) -> int:
            lower = max(0, -lag)
            upper = min(len(x), len(y) - lag)
            return max(0, upper - lower)

        for item in report.lags:
            self.assertEqual(item.effective_overlap_count, expected_count(item.lag), item.lag)
            if item.effective_overlap_count < 2:
                self.assertIsNone(item.coefficient)
            self.assertLessEqual(item.effective_overlap_count, min(len(x), len(y)))

        for impossible_lag in (-10, -9, -8, -7, -6, -5, 4, 5, 6, 7, 8, 9, 10):
            item = report.get(impossible_lag)
            assert item is not None
            self.assertEqual(item.effective_overlap_count, 0)
            self.assertEqual(item.state, "no_overlap")

    def test_timestamp_record_permutation_is_identity_order_invariant(self) -> None:
        rng = random.Random(50071)
        times = list(range(120))
        values = [rng.gauss(0, 1) for _ in times]
        records = [{"time": t, "value": v} for t, v in zip(times, values)]
        shuffled = records[:]
        rng.shuffle(shuffled)
        left = {"times": times, "values": values}
        right = {"times": [2 * i for i in range(60)], "values": [rng.gauss(0, 1) for _ in range(60)]}
        permuted_left = {"samples": shuffled}
        original = scan_lags(left, right, lag_min=-15, lag_max=15, tick_seconds=1)
        permuted = scan_lags(permuted_left, right, lag_min=-15, lag_max=15, tick_seconds=1)
        self.assertEqual(permuted.best_lag, original.best_lag)
        for old, new in zip(original.lags, permuted.lags):
            self.assertEqual(old.effective_overlap_count, new.effective_overlap_count)
            self.assertAlmostEqual(old.coefficient or 0.0, new.coefficient or 0.0, places=12)

    def test_report_state_count_follows_active_lags(self) -> None:
        x = list(range(80))
        y = [value + 2 for value in x]
        report = scan_lags(x, y, lag_min=-40, lag_max=40, backend="python")
        self.assertEqual(len(report.lags), 81)
        self.assertEqual(report.summary["active_lag_state_count"], 81)
        self.assertEqual(report.summary["state_complexity"], "O(lag_count)")
        self.assertEqual(report.best_lag, 0)


class ShardMergeTests(unittest.TestCase):
    def test_shard_order_and_chunking_match_whole_scan(self) -> None:
        rng = random.Random(41750071)
        left_times = list(range(120))
        left_values = [rng.gauss(0, 1) + 0.01 * i for i in range(120)]
        right_times = [4 * i for i in range(30)]
        right_values = [left_values[max(0, t - 12)] + rng.gauss(0, 0.02) for t in right_times]
        left = {"times": left_times, "values": left_values}
        right = {"times": right_times, "values": right_values}
        options = {"lag_min": -20, "lag_max": 20, "tick_seconds": 1, "backend": "native"}
        whole = scan_lags(left, right, **options).to_dict()

        left_chunks = [left_times[:31], left_times[31:77], left_times[77:]]
        left_value_chunks = [left_values[:31], left_values[31:77], left_values[77:]]
        right_chunks = [right_times[:10], right_times[10:22], right_times[22:]]
        right_value_chunks = [right_values[:10], right_values[10:22], right_values[22:]]

        ordered = LagScanSession(**options)
        for index in range(3):
            ordered.add_shard(
                {"times": left_chunks[index], "values": left_value_chunks[index]},
                {"times": right_chunks[index], "values": right_value_chunks[index]},
                shard_id=f"{index:03d}",
            )
        ordered_report = ordered.finish().to_dict()
        self.assertEqual(ordered_report["best_lag"], whole["best_lag"])
        self.assertEqual(ordered_report["lags"], whole["lags"])

        reversed_session = LagScanSession(**options)
        for index in [2, 0, 1]:
            reversed_session.add_shard(
                {"times": left_chunks[index], "values": left_value_chunks[index]},
                {"times": right_chunks[index], "values": right_value_chunks[index]},
                shard_id=f"{index:03d}",
            )
        reversed_report = reversed_session.finish().to_dict()
        self.assertEqual(reversed_report["lags"], whole["lags"])


class CliTests(unittest.TestCase):
    def test_cli_scan_job_and_empty_stdin(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lag-cli-") as temporary:
            root = Path(temporary)
            job_path = root / "job.json"
            output_path = root / "report.json"
            job = {
                "left": [0, 1, 4, 9, 16],
                "right": [0, 0, 0, 1, 4],
                "lag_min": -1,
                "lag_max": 3,
                "backend": "python",
            }
            job_path.write_text(json.dumps(job), encoding="utf-8")
            process = subprocess.run(
                [sys.executable, "-m", "cross_lag_audit", "scan", "--job", str(job_path), "--output", str(output_path)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["best_lag"], 2)
            self.assertTrue(all(math.isfinite(item["coefficient"]) for item in report["lags"] if item["coefficient"] is not None))

            empty_process = subprocess.run(
                [sys.executable, "-m", "cross_lag_audit", "scan", "--max-lag", "1", "--backend", "python"],
                cwd=ROOT,
                input=json.dumps({"left": [], "right": []}),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(empty_process.returncode, 0, empty_process.stderr)
            empty_report = json.loads(empty_process.stdout)
            self.assertEqual(empty_report["status"], "empty_input")
            self.assertEqual(len(empty_report["lags"]), 3)


if __name__ == "__main__":
    unittest.main()
