from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.frozen_cases import FROZEN_CASES
from tests.reference import reference_report

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "release" / "attributable-audit"


def run_cli(input_paths: list[Path], output_path: Path, confidence: float = 0.95) -> dict:
    if not BINARY.exists():
        raise unittest.SkipTest(f"release binary not built: {BINARY}; run ./run_all_tests.sh")
    command = [
        str(BINARY), "estimate",
        *[str(path) for path in input_paths],
        "--output", str(output_path),
        "--confidence", str(confidence),
        "--compact",
    ]
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise AssertionError(f"CLI failed {completed.returncode}: {completed.stderr}\n{completed.stdout}")
    return json.loads(output_path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records), encoding="utf-8")


def write_shards(directory: Path, records: list[dict], shard_count: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    paths = []
    for index in range(shard_count):
        start = index * len(shuffled) // shard_count
        end = (index + 1) * len(shuffled) // shard_count
        path = directory / f"shard-{index:03d}.jsonl"
        write_jsonl(path, shuffled[start:end])
        paths.append(path)
    return paths


def assert_close_value(testcase: unittest.TestCase, actual: object, expected: object, path: str) -> None:
    if expected is None:
        testcase.assertIsNone(actual, path)
    elif isinstance(expected, float):
        testcase.assertIsInstance(actual, (int, float), path)
        testcase.assertTrue(
            abs(float(actual) - expected) <= 1e-10 * max(1.0, abs(expected)),
            f"{path}: {actual!r} != {expected!r}",
        )
    else:
        testcase.assertEqual(actual, expected, path)


def assert_report_matches_reference(testcase: unittest.TestCase, actual: dict, expected: dict) -> None:
    for key in (
        "status", "exposed_event_count", "unexposed_event_count",
        "exposed_population", "unexposed_population", "valid_population",
        "attributable_fraction", "population_attributable_fraction",
    ):
        assert_close_value(testcase, actual.get(key), expected.get(key), key)

    for key, value in expected["counts"].items():
        if key in ("input_records", "unique_persons", "valid_persons",
                   "duplicate_identity_count", "group_count", "missing_group_count"):
            testcase.assertEqual(actual["counts"][key], value, f"counts.{key}")

    actual_interval = actual["interval"]
    expected_interval = expected["interval"]
    testcase.assertEqual(actual_interval["status"], expected_interval["status"], "interval.status")
    for key in ("point", "lower", "upper", "risk_ratio", "standard_error",
                "risk_ratio_lower", "risk_ratio_upper",
                "population_point", "population_lower", "population_upper"):
        assert_close_value(testcase, actual_interval.get(key), expected_interval.get(key), f"interval.{key}")

    actual_duplicate_ids = [item["person_id"] for item in actual["duplicate_identities"]]
    testcase.assertEqual(actual_duplicate_ids, expected["duplicate_identities"])
    testcase.assertEqual(
        [group["group_label"] for group in actual["groups"]],
        [group["group_label"] for group in expected["groups"]],
        "group order",
    )
    for actual_group, expected_group in zip(actual["groups"], expected["groups"]):
        testcase.assertEqual(actual_group["missing_group"], expected_group["missing_group"])
        testcase.assertEqual(actual_group["table"]["valid_population"], expected_group["table"]["valid_population"])
        for key in (
            "status", "exposed_event_count", "unexposed_event_count",
            "exposed_population", "unexposed_population", "valid_population",
            "attributable_fraction",
        ):
            assert_close_value(
                testcase,
                actual_group["table"].get(key),
                expected_group["table"].get(key),
                f"group.{expected_group['group_label']}.{key}",
            )


class FrozenScenarioTests(unittest.TestCase):
    def test_all_frozen_cases_match_reference_and_expected_counts(self) -> None:
        for name, case in FROZEN_CASES.items():
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory(prefix=f"af-{name}-") as temporary:
                    directory = Path(temporary)
                    input_path = directory / "input.jsonl"
                    output_path = directory / "report.json"
                    write_jsonl(input_path, case["records"])
                    actual = run_cli([input_path], output_path)
                    expected = reference_report(case["records"])
                    assert_report_matches_reference(self, actual, expected)

                    wanted = case["expected"]
                    self.assertEqual(actual["status"], wanted["status"], name)
                    self.assertEqual(actual["valid_population"], wanted["valid_population"], name)
                    for root_key in (
                        "unique_persons", "exposed_population", "unexposed_population",
                        "exposed_event_count", "unexposed_event_count",
                        "duplicate_identity_count", "group_count", "missing_group_count",
                        "duplicate_record_count",
                    ):
                        if root_key in wanted:
                            if root_key in actual["counts"]:
                                self.assertEqual(actual["counts"][root_key], wanted[root_key], f"{name}.{root_key}")
                            else:
                                self.assertEqual(actual.get(root_key), wanted[root_key], f"{name}.{root_key}")
                    if wanted.get("attributable_fraction") is None:
                        self.assertIsNone(actual["attributable_fraction"], name)
                    else:
                        self.assertAlmostEqual(actual["attributable_fraction"], wanted["attributable_fraction"], places=12, msg=name)
                    self.assertEqual(actual["interval"]["status"], wanted["interval_status"], name)


class ShardParityTests(unittest.TestCase):
    def test_random_shards_and_order_match_reference(self) -> None:
        rng = random.Random(50076)
        for scenario in range(24):
            records = []
            people = [f"u-{scenario}-{index}" for index in range(rng.randint(20, 90))]
            groups = [None, "A", "B", "C", "unknown"]
            for person_index, person in enumerate(people):
                group = rng.choice(groups)
                version = rng.randint(1, 5)
                records.append({
                    "person_id": person,
                    "group": group,
                    "group_version": version,
                    "exposed": rng.random() < 0.55,
                    "event": rng.random() < 0.35,
                    "version": version,
                })
                if rng.random() < 0.22:
                    records.append(dict(records[-1]))
                if rng.random() < 0.12:
                    records.append({
                        "person_id": person,
                        "event": rng.choice([True, False]),
                        "event_version": version + 1,
                        "version": version + 1,
                    })

            with tempfile.TemporaryDirectory(prefix="af-shards-") as temporary:
                directory = Path(temporary)
                shards = write_shards(directory, records, shard_count=rng.randint(2, 6), seed=1000 + scenario)
                forward_output = directory / "forward.json"
                reverse_output = directory / "reverse.json"
                forward = run_cli(shards, forward_output)
                reverse = run_cli(list(reversed(shards)), reverse_output)
                shuffled_records = []
                for path in shards:
                    shuffled_records.extend(json.loads(line) for line in path.read_text().splitlines() if line)
                expected = reference_report(shuffled_records)
                assert_report_matches_reference(self, forward, expected)
                assert_report_matches_reference(self, reverse, expected)


class CliBenchmarkSmokeTests(unittest.TestCase):
    def test_bench_command_runs(self) -> None:
        if not BINARY.exists():
            raise unittest.SkipTest("release binary not built")
        completed = subprocess.run(
            [str(BINARY), "bench", "--records", "200000", "--rounds", "1", "--compact"],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["records"], 200000)
        self.assertGreater(report["median_records_per_second"], 100_000)


if __name__ == "__main__":
    unittest.main()
