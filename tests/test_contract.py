from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paired_binary_audit import PairBinaryAuditor, analyze_long_events, analyze_records, analyze_shards
from paired_binary_audit.native import native_available, native_tally_events
from reference.high_precision_reference import brute_force_reference
from tests.frozen_cases import FROZEN_CASES, SHARD_RECONCILIATION


class FrozenContractTests(unittest.TestCase):
    def assertReportMatchesExpected(self, report: dict, expected: dict) -> None:
        for key, value in expected.items():
            if key.startswith("interval_"):
                if key == "interval_lower":
                    self.assertIsNotNone(report["interval"])
                    self.assertAlmostEqual(report["interval"]["lower"], value, places=12)
                elif key == "interval_upper":
                    self.assertIsNotNone(report["interval"])
                    self.assertAlmostEqual(report["interval"]["upper"], value, places=12)
                elif key == "interval_point":
                    self.assertIsNotNone(report["interval"])
                    self.assertAlmostEqual(report["interval"]["point_estimate"], value, places=12)
                continue
            if key == "interval":
                if value is None:
                    self.assertIsNone(report["interval"])
                else:
                    self.assertIsNotNone(report["interval"])
                continue
            if key in report:
                self.assertEqual(report[key], value, msg=f"top-level {key}")
            else:
                self.assertEqual(report["counts"][key], value, msg=f"counts.{key}")

    def test_all_frozen_cases_python_and_reference(self) -> None:
        for name, case in FROZEN_CASES.items():
            with self.subTest(case=name):
                events = case["events"]
                report = analyze_long_events(events, backend="python")
                self.assertReportMatchesExpected(report, case["expected"])

                oracle = brute_force_reference(events)
                for key in (
                    "valid_pairs",
                    "concordant_pairs",
                    "discordant_pairs",
                    "both_zero_pairs",
                    "both_one_pairs",
                    "a0_b1_increase",
                    "a1_b0_decrease",
                    "one_sided_missing_identities",
                    "conflicting_identities",
                    "anomalous_identities",
                    "duplicate_side_records",
                    "first_anomaly_identity",
                    "direction",
                ):
                    self.assertEqual(report["counts"].get(key, report.get(key)), oracle[key], msg=key)

                if oracle["interval_decimal"] is None:
                    self.assertIsNone(report["interval"])
                else:
                    interval = report["interval"]
                    self.assertAlmostEqual(
                        interval["lower"], float(Decimal(oracle["interval_decimal"]["lower"])), places=18
                    )
                    self.assertAlmostEqual(
                        interval["upper"], float(Decimal(oracle["interval_decimal"]["upper"])), places=18
                    )

    @unittest.skipUnless(native_available(), "native library is not built")
    def test_native_kernel_matches_python_on_frozen_cases(self) -> None:
        for name, case in FROZEN_CASES.items():
            with self.subTest(case=name):
                python_report = analyze_long_events(case["events"], backend="python")
                native_report = analyze_long_events(case["events"], backend="native")
                for key in (
                    "status",
                    "direction",
                    "direction_sign",
                    "valid_pairs",
                    "concordant_pairs",
                    "discordant_pairs",
                    "first_anomaly_identity",
                ):
                    self.assertEqual(native_report[key], python_report[key], msg=key)
                self.assertEqual(native_report["counts"], python_report["counts"])
                self.assertEqual(native_report["interval"], python_report["interval"])

    def test_shard_splits_and_reversed_arrival_are_identical(self) -> None:
        canonical = analyze_long_events(SHARD_RECONCILIATION, backend="python")
        rng = random.Random(20261212)

        # Split by cyclic assignment so identities can cross shards.
        shards: list[list[tuple]] = [[] for _ in range(5)]
        for index, event in enumerate(SHARD_RECONCILIATION):
            shards[index % 5].append(event)
        for shard in shards:
            rng.shuffle(shard)
        rng.shuffle(shards)

        sharded = analyze_shards(shards)
        self.assertEqual(sharded, canonical)

        reversed_events = list(reversed(SHARD_RECONCILIATION))
        self.assertEqual(analyze_long_events(reversed_events, backend="python"), canonical)

    def test_empty_and_one_sided_never_fill_missing_side(self) -> None:
        empty = analyze_records([])
        self.assertEqual(empty["status"], "empty")
        self.assertEqual(empty["valid_pairs"], 0)
        self.assertIsNone(empty["interval"])
        self.assertIsNone(empty["first_anomaly_identity"])

        report = analyze_records([
            {"identity": "missing-b", "side": "before", "value": 0},
            {"identity": "complete", "before": 0, "after": 1},
            {"identity": "empty-value", "side": "after", "value": None},
        ])
        self.assertEqual(report["valid_pairs"], 1)
        self.assertEqual(report["discordant_pairs"], 1)
        self.assertEqual(report["first_anomaly_identity"], "empty-value")
        missing_b = next(item for item in report["anomalies"] if item["identity"] == "missing-b")
        self.assertIn("missing_side_B", missing_b["reasons"])

    def test_discordant_pairs_are_not_dropped(self) -> None:
        report = analyze_records([
            {"identity": "a", "before": 1, "after": 0},
            {"identity": "b", "before": 0, "after": 1},
            {"identity": "c", "before": 0, "after": 0},
        ])
        self.assertEqual(report["valid_pairs"], 3)
        self.assertEqual(report["concordant_pairs"], 1)
        self.assertEqual(report["discordant_pairs"], 2)
        self.assertEqual(report["counts"]["a0_b1_increase"], 1)
        self.assertEqual(report["counts"]["a1_b0_decrease"], 1)

    def test_repeated_pair_submission_is_not_second_denominator(self) -> None:
        auditor = PairBinaryAuditor()
        for _ in range(4):
            auditor.add_pair("dup", 0, 1)
        auditor.add_pair("other", 1, 0)
        report = auditor.result()
        self.assertEqual(report["valid_pairs"], 2)
        self.assertEqual(report["discordant_pairs"], 2)
        self.assertEqual(report["first_anomaly_identity"], None)

    def test_conflicting_duplicate_is_order_independent_and_excluded(self) -> None:
        forward = analyze_long_events([
            ("u", 0, 0), ("u", 0, 1), ("u", 1, 0),
        ])
        backward = analyze_long_events([
            ("u", 0, 1), ("u", 1, 0), ("u", 0, 0),
        ])
        self.assertEqual(forward["valid_pairs"], 0)
        self.assertEqual(backward["valid_pairs"], 0)
        self.assertEqual(forward["first_anomaly_identity"], "u")
        self.assertEqual(backward["first_anomaly_identity"], "u")
        self.assertEqual(forward["counts"]["conflicting_identities"], 1)
        self.assertEqual(backward["counts"]["conflicting_identities"], 1)

    def test_state_grows_only_with_identities(self) -> None:
        auditor = PairBinaryAuditor()
        for i in range(100_000):
            auditor.add_pair(f"user-{i:06d}", i % 2, (i // 2) % 2)
        self.assertEqual(len(auditor._states), 100_000)
        for i in range(100_000):
            auditor.add_pair(f"user-{i:06d}", i % 2, (i // 2) % 2)
        self.assertEqual(len(auditor._states), 100_000)
        report = auditor.result()
        self.assertEqual(report["valid_pairs"], 100_000)

    def test_randomized_matches_independent_reference(self) -> None:
        rng = random.Random(50064)
        for case_index in range(80):
            n = rng.randint(0, 80)
            events = []
            for i in range(n):
                identity = f"u-{rng.randint(0, 35):03d}"
                side = rng.randrange(2)
                value = rng.choice([0, 0, 1, 1, None])
                events.append((identity, side, value))
                if rng.random() < 0.25:
                    events.append((identity, side, rng.choice([0, 1])))
            rng.shuffle(events)
            report = analyze_long_events(events, backend="python")
            oracle = brute_force_reference(events)
            for key in (
                "valid_pairs",
                "concordant_pairs",
                "discordant_pairs",
                "a0_b1_increase",
                "a1_b0_decrease",
                "anomalous_identities",
                "duplicate_side_records",
                "first_anomaly_identity",
                "direction",
            ):
                actual = report["counts"].get(key, report.get(key))
                self.assertEqual(actual, oracle[key], msg=(case_index, key, events))

    def test_cli_jsonl_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            jsonl_path = Path(temp_dir) / "shard.jsonl"
            jsonl_path.write_text(
                "\n".join([
                    json.dumps({"user_id": "u1", "phase": "before", "result": 0}),
                    json.dumps({"user_id": "u1", "phase": "after", "result": 1}),
                    json.dumps({"user_id": "u2", "phase": "before", "result": 1}),
                    json.dumps({"user_id": "u2", "phase": "after", "result": 0}),
                ]),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [sys.executable, "-m", "paired_binary_audit.cli", "analyze", str(jsonl_path)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
            )
            report = json.loads(completed.stdout)
            self.assertEqual(report["valid_pairs"], 2)
            self.assertEqual(report["discordant_pairs"], 2)
            self.assertEqual(report["direction"], "balanced")

            csv_path = Path(temp_dir) / "data.csv"
            csv_path.write_text(
                "identity,side,value\n"
                "a,before,0\n"
                "a,after,1\n"
                "b,before,0\n"
                "b,after,0\n",
                encoding="utf-8",
            )
            completed = subprocess.run(
                [sys.executable, "-m", "paired_binary_audit.cli", "analyze", str(csv_path), "--pretty"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
            )
            report = json.loads(completed.stdout)
            self.assertEqual(report["valid_pairs"], 2)
            self.assertEqual(report["concordant_pairs"], 1)
            self.assertEqual(report["discordant_pairs"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
