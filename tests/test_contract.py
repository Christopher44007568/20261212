from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sample_proportion_check.reference import analyze_jsonl, analyze_scenario

BINARY = ROOT / "build" / "sample-proportion-audit"


def ensure_binary() -> None:
    if not BINARY.exists():
        subprocess.run(["make", "-C", str(ROOT), "build"], check=True,
                       capture_output=True, text=True)


def run_cli(mode: str, payload: object | None = None, *, text: str | None = None,
             filename: str = "input.json", args: list[str] | None = None) -> dict:
    ensure_binary()
    with tempfile.TemporaryDirectory() as temporary:
        input_path = Path(temporary) / filename
        if payload is not None:
            input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        elif text is not None:
            input_path.write_text(text, encoding="utf-8")
        output_path = Path(temporary) / "report.json"
        command = [
            str(BINARY), mode, "--input", str(input_path),
            "--output", str(output_path), * (args or []),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise AssertionError(f"CLI failed: {result.stderr}\n{result.stdout}")
        return json.loads(output_path.read_text(encoding="utf-8"))


def frozen_shuffled_scenario() -> dict:
    a_users = [{"user_id": f"a{i:02d}", "group": "A"} for i in range(10)]
    b_users = [{"user_id": f"b{i:02d}", "group": "B"} for i in range(10)]
    unknown = {"user_id": "u-unknown", "group": "default"}
    late_sequence = {
        "batch_id": "batch-seq-2",
        "sequence": 2,
        "records": b_users,
    }
    early_sequence = {
        "batch_id": "batch-seq-1",
        "sequence": 1,
        "records": [unknown, *a_users],
    }
    return {
        "known_groups": ["A", "B"],
        "expected_proportions": {"A": "1/2", "B": "1/2"},
        # The canonical early batch arrives after the higher-sequence batch.
        "batches": [late_sequence, early_sequence],
    }


class EdgeCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_binary()

    def test_empty_scenario(self) -> None:
        report = run_cli("scenario", {
            "known_groups": ["A", "B"],
            "expected_proportions": {"A": "1/2", "B": "1/2"},
            "batches": [],
        })
        self.assertEqual(report["schema_version"], "sample-proportion-check/1.0")
        self.assertEqual(report["input_summary"]["input_record_count"], 0)
        self.assertEqual([group["group_id"] for group in report["groups"]], ["A", "B"])
        self.assertEqual(report["batches"], [])
        self.assertEqual(report["batch_status_counts"], {
            "accepted": 0,
            "accepted_with_anomalies": 0,
            "accepted_with_conflicts": 0,
        })

    def test_empty_jsonl_with_cli_known_groups(self) -> None:
        report = run_cli(
            "audit-jsonl", text="\n", filename="empty.jsonl",
            args=["--known-groups", "A,B"],
        )
        self.assertEqual(report["input_summary"]["input_record_count"], 0)
        self.assertEqual(report["input_summary"]["unique_user_count"], 0)
        self.assertEqual([group["group_id"] for group in report["groups"]], ["A", "B"])
        self.assertTrue(all(group["count"] == 0 for group in report["groups"]))
        self.assertTrue(all(group["direction"] == "not_evaluated" for group in report["groups"]))
        self.assertEqual(report["batches"], [])

    def test_empty_known_group_and_single_group(self) -> None:
        report = run_cli("scenario", {
            "known_groups": ["control", "empty_arm"],
            "expected_proportions": {"control": "1", "empty_arm": "0"},
            "batches": [{
                "batch_id": "single",
                "sequence": 1,
                "records": [{"user_id": "u1", "group": "control"}],
            }],
        })
        groups = {group["group_id"]: group for group in report["groups"]}
        self.assertEqual(list(groups), ["control", "empty_arm"])
        self.assertEqual(groups["control"]["count"], 1)
        self.assertEqual(groups["control"]["direction"], "balanced")
        self.assertEqual(groups["empty_arm"]["count"], 0)
        self.assertEqual(groups["empty_arm"]["identity_status"], "known")
        self.assertIsNone(groups["empty_arm"]["first_anomaly"])
        self.assertEqual(report["verdict"], "passed")

    def test_unknown_and_missing_remain_separate_buckets(self) -> None:
        report = run_cli("scenario", {
            "known_groups": ["A"],
            "batches": [{
                "batch_id": "mixed",
                "sequence": 1,
                "records": [
                    {"user_id": "u1", "group": "A"},
                    {"user_id": "u2", "group": "default"},
                    {"user_id": "u3", "group": ""},
                    {"user_id": "u4", "group": "unknown_9"},
                ],
            }],
        })
        groups = {group["group_id"]: group for group in report["groups"]}
        self.assertEqual(list(groups), ["", "A", "default", "unknown_9"])
        self.assertEqual(groups["A"]["count"], 1)
        self.assertEqual(groups["default"]["count"], 1)
        self.assertEqual(groups[""]["count"], 1)
        self.assertEqual(groups["unknown_9"]["count"], 1)
        self.assertEqual(groups["default"]["first_anomaly"]["code"], "unknown_group")
        self.assertEqual(groups["unknown_9"]["first_anomaly"]["code"], "unknown_group")
        self.assertEqual(groups[""]["first_anomaly"]["code"], "missing_group")
        self.assertEqual(report["input_summary"]["unknown_group_count"], 3)
        self.assertEqual(report["first_anomaly"]["code"], "unknown_group")
        self.assertEqual(report["first_anomaly"]["user_id"], "u2")
        self.assertEqual(report["first_anomaly"]["group_id"], "default")

    def test_conflicting_group_keeps_first_canonical_ownership(self) -> None:
        report = run_cli("scenario", {
            "known_groups": ["A", "B"],
            "expected_proportions": {"A": "1/2", "B": "1/2"},
            "batches": [
                {"batch_id": "late-seq-2", "sequence": 2,
                 "records": [{"user_id": "u", "group": "B"}]},
                {"batch_id": "early-seq-1", "sequence": 1,
                 "records": [{"user_id": "u", "group": "A"}]},
            ],
        })
        groups = {group["group_id"]: group for group in report["groups"]}
        self.assertEqual(groups["A"]["count"], 1)
        self.assertEqual(groups["B"]["count"], 0)
        self.assertEqual(groups["B"]["conflicting_duplicate_count"], 1)
        self.assertEqual(report["verdict"], "integrity_failure")
        anomaly = report["first_anomaly"]
        self.assertEqual(anomaly["code"], "conflicting_user_group")
        self.assertEqual(anomaly["group_id"], "B")
        self.assertEqual(anomaly["existing_group_id"], "A")
        self.assertEqual(anomaly["existing_batch_id"], "early-seq-1")
        batches = {batch["batch_id"]: batch for batch in report["batches"]}
        self.assertEqual(batches["early-seq-1"]["status"], "accepted")
        self.assertEqual(batches["late-seq-2"]["status"], "accepted_with_conflicts")

    def test_jsonl_stream_with_unicode_escapes_and_cli_config(self) -> None:
        text = (
            '{"batch_id":"b1","user_id":"u\\u00e9","group":"contr\\u00f4le"}\n'
            '{"batch_id":"b1","user_id":"ué","group":"contrôle"}\n'
        )
        report = run_cli(
            "audit-jsonl", text=text, filename="unicode.jsonl",
            args=["--known-groups", "contrôle", "--expected", "contrôle=1"],
        )
        groups = {group["group_id"]: group for group in report["groups"]}
        self.assertIn("contrôle", groups)
        group = groups["contrôle"]
        self.assertTrue(group["known_identity"])
        self.assertEqual(group["count"], 1)
        self.assertEqual(group["duplicate_record_count"], 1)
        anomaly = group["first_anomaly"]
        self.assertEqual(anomaly["code"], "duplicate_user")
        self.assertEqual(anomaly["user_id"], "ué")
        self.assertEqual(anomaly["occurrence"], 2)


class FrozenScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_binary()

    def test_overall_proportion_normal_but_early_unknown_is_first(self) -> None:
        scenario = frozen_shuffled_scenario()
        report = run_cli("scenario", payload=scenario)
        summary = report["input_summary"]
        self.assertEqual(summary["input_record_count"], 21)
        self.assertEqual(summary["unique_user_count"], 21)
        self.assertEqual(summary["distinct_group_count"], 3)
        groups = {group["group_id"]: group for group in report["groups"]}
        self.assertEqual(groups["A"]["count"], 10)
        self.assertEqual(groups["B"]["count"], 10)
        self.assertEqual(groups["default"]["count"], 1)
        self.assertEqual(groups["A"]["known_share_exact"], "10/20")
        self.assertEqual(groups["B"]["known_share_exact"], "10/20")
        self.assertEqual(groups["A"]["deviation_exact"], "-1/42")
        self.assertEqual(report["overall_direction"], "mixed_with_unknown")
        first = report["first_anomaly"]
        self.assertIsNotNone(first)
        self.assertEqual(first["code"], "unknown_group")
        self.assertEqual(first["user_id"], "u-unknown")
        self.assertEqual(first["batch_id"], "batch-seq-1")
        self.assertEqual(first["batch_sequence"], 1)
        self.assertEqual(first["record_index"], 0)
        self.assertEqual(first["canonical_rank"], 0)

    def test_shuffled_frozen_scenario_first_anomaly_survives(self) -> None:
        scenario = frozen_shuffled_scenario()
        ordered = run_cli("scenario", payload=scenario)

        swapped = json.loads(json.dumps(scenario))
        swapped["batches"] = list(reversed(swapped["batches"]))
        swapped_report = run_cli("scenario", payload=swapped)
        self.assertEqual(
            (ordered["first_anomaly"]["code"], ordered["first_anomaly"]["user_id"],
             ordered["first_anomaly"]["batch_id"]),
            (swapped_report["first_anomaly"]["code"], swapped_report["first_anomaly"]["user_id"],
             swapped_report["first_anomaly"]["batch_id"]),
        )
        self.assertEqual(ordered["input_summary"], swapped_report["input_summary"])
        self.assertEqual(
            [(group["group_id"], group["count"]) for group in ordered["groups"]],
            [(group["group_id"], group["count"]) for group in swapped_report["groups"]],
        )

        shuffled_records = json.loads(json.dumps(scenario))
        early = shuffled_records["batches"][1]
        random.Random(77).shuffle(early["records"])
        shuffled_report = run_cli("scenario", payload=shuffled_records)
        self.assertEqual(shuffled_report["first_anomaly"]["code"], "unknown_group")
        self.assertEqual(shuffled_report["first_anomaly"]["user_id"], "u-unknown")
        self.assertEqual(shuffled_report["first_anomaly"]["batch_id"], "batch-seq-1")


class RandomDifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_binary()

    def test_random_jsonl_batches_match_stream_reference(self) -> None:
        rng = random.Random(50077)
        for case_index in range(24):
            rows = []
            for _ in range(rng.randint(20, 180)):
                batch_id = f"b{rng.randrange(0, 6):02d}"
                choice = rng.random()
                if choice < 0.08:
                    row = {"batch_id": batch_id, "user_id": "", "group": rng.choice(["A", "B", "X", ""])}
                elif choice < 0.13:
                    row = {"batch_id": batch_id, "group": rng.choice(["A", "B", "X", ""])}
                else:
                    row = {
                        "batch_id": batch_id,
                        "user_id": f"u{rng.randrange(0, 35):04d}",
                        "group": rng.choice(["A", "B", "X", "default", ""]),
                    }
                if rng.random() < 0.2:
                    rows.append(dict(row))
                rows.append(row)
            rng.shuffle(rows)
            text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
            actual = run_cli(
                "audit-jsonl", text=text, filename=f"random-{case_index}.jsonl",
                args=["--known-groups", "A,B", "--expected", "A=1/2,B=1/2"],
            )
            expected = analyze_jsonl(rows, ["A", "B"], {"A": "1/2", "B": "1/2"})
            self.assertEqual(actual, expected, msg=f"JSONL differential case {case_index}")

    def test_random_shuffled_scenarios_match_reference(self) -> None:
        rng = random.Random(770077)
        known_choices = ["A", "B", "control", "treatment"]
        unknown_choices = ["X", "default", "", "unknown_9", "café"]
        for case_index in range(20):
            known = rng.sample(known_choices, rng.randint(1, 3))
            scenario = {
                "known_groups": known,
                "expected_proportions": {
                    group: rng.choice(["1/2", "1/3", "1/4", "0.25", "1"])
                    for group in known
                },
                "batches": [],
            }
            for batch_index in range(rng.randint(1, 7)):
                records = []
                for _ in range(rng.randint(0, 28)):
                    if rng.random() < 0.08:
                        record = {"user_id": "", "group": rng.choice(known + unknown_choices)}
                    elif rng.random() < 0.05:
                        record = {"group": rng.choice(known + unknown_choices)}
                    else:
                        record = {
                            "user_id": f"u{rng.randrange(0, 16):03d}",
                            "group": rng.choice(known + unknown_choices),
                        }
                    if rng.random() < 0.22:
                        records.append(dict(record))
                    records.append(record)
                rng.shuffle(records)
                scenario["batches"].append({
                    "batch_id": f"batch-{case_index}-{batch_index}",
                    "sequence": rng.randint(0, 6),
                    "records": records,
                })
            rng.shuffle(scenario["batches"])
            actual = run_cli("scenario", payload=scenario)
            expected = analyze_scenario(scenario)
            self.assertEqual(actual, expected, msg=f"scenario differential case {case_index}")


if __name__ == "__main__":
    unittest.main()
