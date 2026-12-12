from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from scale_audit import (
    AuditStateError,
    DuplicateQuestionnaireError,
    ItemVersionConflictError,
    ScaleAuditor,
    audit_scale,
    audit_shards,
    reference_audit,
    report_identity_signature,
)
from scale_audit.core import close_float

ROOT = Path(__file__).resolve().parents[1]


def assert_report_matches_reference(
    testcase: unittest.TestCase,
    report,
    reference,
    *,
    tolerance: float = 1e-10,
) -> None:
    testcase.assertEqual(report.status, reference.status)
    testcase.assertEqual(report.coefficient_name, reference.coefficient_name)
    testcase.assertEqual(report.item_order, reference.item_order)
    testcase.assertEqual(report.reverse_item_ids, reference.reverse_item_ids)
    testcase.assertEqual(report.reverse_items, reference.reverse_items)
    testcase.assertEqual(report.item_versions, reference.item_versions)
    testcase.assertEqual(report.constant_item_ids, reference.constant_item_ids)
    testcase.assertEqual(report.valid_questionnaire_count, reference.valid_questionnaire_count)
    testcase.assertEqual(
        report.unique_questionnaire_count,
        reference.unique_questionnaire_count,
    )
    testcase.assertEqual(
        report.raw_questionnaire_records,
        reference.raw_questionnaire_records,
    )
    testcase.assertEqual(
        report.duplicate_questionnaire_records,
        reference.duplicate_questionnaire_records,
    )
    testcase.assertEqual(
        report.excluded_questionnaire_count,
        reference.excluded_questionnaire_count,
    )
    testcase.assertEqual(report.missing_score_count, reference.missing_score_count)
    testcase.assertEqual(report.reverse_transform_count, reference.reverse_transform_count)
    testcase.assertEqual(report.pair_accumulator_count, reference.pair_accumulator_count)

    if report.coefficient is None:
        testcase.assertIsNone(reference.coefficient)
    else:
        testcase.assertIsNotNone(reference.coefficient)
        testcase.assertTrue(
            close_float(report.coefficient, float(reference.coefficient), tolerance=tolerance),
            msg=f"alpha {report.coefficient!r} vs {reference.coefficient!r}",
        )

    for actual_row, expected_row in zip(report.item_covariance, reference.item_covariance):
        for actual, expected in zip(actual_row, expected_row):
            if actual is None:
                testcase.assertIsNone(expected)
            else:
                testcase.assertIsNotNone(expected)
                testcase.assertTrue(
                    close_float(actual, float(expected), tolerance=tolerance),
                    msg=f"covariance {actual!r} vs {expected!r}",
                )

    for actual, expected in zip(report.item_variances, reference.item_variances):
        if actual is None:
            testcase.assertIsNone(expected)
        else:
            testcase.assertTrue(close_float(actual, float(expected), tolerance=tolerance))

    if report.total_variance is None:
        testcase.assertIsNone(reference.total_variance)
    else:
        testcase.assertIsNotNone(reference.total_variance)
        testcase.assertTrue(
            close_float(report.total_variance, float(reference.total_variance), tolerance=tolerance)
        )


def statistical_dict(report) -> dict:
    data = report.to_dict()
    data.pop("shard_status", None)
    data.pop("warnings", None)
    return data


HAND_ITEMS = [
    "I1",
    {"item_id": "R2", "version": "v2", "reverse": True},
    "I3",
]

HAND_RECORDS = [
    {"questionnaire_id": "q1", "responses": {"I1": 1, "R2": 5, "I3": 3}},
    {"questionnaire_id": "q2", "responses": {"I1": 2, "R2": 4, "I3": 4}},
    {"questionnaire_id": "q3", "responses": {"I1": 3, "R2": 4, "I3": 5}},
    {"questionnaire_id": "q4", "responses": {"I1": 4, "R2": 3, "I3": 6}},
    {"questionnaire_id": "q5", "responses": {"I1": 5, "R2": 3, "I3": 7}},
]


class BoundaryCaseTest(unittest.TestCase):
    def test_empty_items_are_an_audit_state_not_a_coefficient(self) -> None:
        report = audit_scale([], items=[])
        reference = reference_audit([], items=[])

        self.assertEqual(report.status, "empty_items")
        self.assertIsNone(report.coefficient)
        self.assertIsNone(report.coefficient_name)
        self.assertEqual(report.item_order, [])
        self.assertEqual(report.reverse_item_ids, [])
        self.assertEqual(report.item_covariance, [])
        self.assertEqual(report.population_item_covariance, [])
        self.assertIsNone(report.total_variance)
        self.assertEqual(report.valid_questionnaire_count, 0)
        self.assertEqual(report.pair_accumulator_count, 0)
        self.assertIsNone(json.loads(report.to_json())["coefficient"])
        assert_report_matches_reference(self, report, reference)

    def test_single_item_never_becomes_alpha(self) -> None:
        records = [[1], [2], [3], [4]]
        report = audit_scale(records, items=["Q1"])
        reference = reference_audit(records, items=["Q1"])

        self.assertEqual(report.status, "single_item")
        self.assertIsNone(report.coefficient)
        self.assertIsNone(report.coefficient_name)
        self.assertEqual(report.item_covariance, [[1.6666666666666667]])
        self.assertEqual(report.total_variance, 1.6666666666666667)
        self.assertEqual(report.population_item_covariance, [[1.25]])
        self.assertIsNone(json.loads(report.to_json())["coefficient"])
        assert_report_matches_reference(self, report, reference)

        reverse_records = [[5], [4], [3], [2]]
        reverse_report = audit_scale(
            reverse_records,
            items=[{"item_id": "R1", "reverse": True}],
        )
        self.assertEqual(reverse_report.reverse_item_ids, ["R1"])
        self.assertEqual(reverse_report.item_covariance, [[1.6666666666666667]])
        self.assertIsNone(reverse_report.coefficient)

    def test_all_constant_items_have_zero_total_variance(self) -> None:
        records = [
            {"questionnaire_id": f"q{i}", "responses": {"A": 3, "B": 4, "C": 5}}
            for i in range(5)
        ]
        report = audit_scale(records, items=["A", "B", "C"])
        reference = reference_audit(records, items=["A", "B", "C"])

        self.assertEqual(report.status, "zero_total_variance")
        self.assertIsNone(report.coefficient)
        self.assertEqual(report.constant_item_ids, ["A", "B", "C"])
        self.assertEqual(report.item_covariance, [[0.0, 0.0, 0.0]] * 3)
        self.assertEqual(report.total_variance, 0.0)
        assert_report_matches_reference(self, report, reference)

    def test_one_constant_item_is_retained_in_alpha(self) -> None:
        records = [
            {"questionnaire_id": "q1", "responses": {"A": 1, "B": 2, "C": 5}},
            {"questionnaire_id": "q2", "responses": {"A": 2, "B": 3, "C": 5}},
            {"questionnaire_id": "q3", "responses": {"A": 3, "B": 4, "C": 5}},
            {"questionnaire_id": "q4", "responses": {"A": 4, "B": 5, "C": 5}},
        ]
        report = audit_scale(records, items=["A", "B", "C"])
        reference = reference_audit(records, items=["A", "B", "C"])

        self.assertEqual(report.status, "ok")
        self.assertEqual(report.constant_item_ids, ["C"])
        self.assertAlmostEqual(report.coefficient, 0.75, places=12)
        self.assertAlmostEqual(report.total_variance, 6.666666666666667, places=12)
        assert_report_matches_reference(self, report, reference)

    def test_missing_scores_are_excluded_and_never_zero_filled(self) -> None:
        complete = HAND_RECORDS
        with_missing = [
            *complete,
            {
                "questionnaire_id": "missing-1",
                "responses": {"I1": 2, "R2": None, "I3": 4},
            },
            {
                "questionnaire_id": "missing-2",
                "responses": {"I1": "", "R2": "3", "I3": "NA"},
            },
        ]
        report = audit_scale(with_missing, items=HAND_ITEMS)
        complete_report = audit_scale(complete, items=HAND_ITEMS)
        reference = reference_audit(with_missing, items=HAND_ITEMS)

        self.assertEqual(report.valid_questionnaire_count, 5)
        self.assertEqual(report.excluded_questionnaire_count, 2)
        self.assertEqual(report.exclusion_reasons, {"missing_scores": 2})
        self.assertEqual(report.missing_score_count, 3)
        self.assertEqual(
            report.item_covariance,
            complete_report.item_covariance,
        )
        self.assertEqual(report.coefficient, complete_report.coefficient)
        assert_report_matches_reference(self, report, reference)

        zero_filled = [
            *complete,
            {"questionnaire_id": "zero-1", "responses": {"I1": 2, "R2": 1, "I3": 4}},
            {"questionnaire_id": "zero-2", "responses": {"I1": 0, "R2": 3, "I3": 0}},
        ]
        zero_report = audit_scale(zero_filled, items=HAND_ITEMS)
        self.assertNotAlmostEqual(report.coefficient, zero_report.coefficient, places=6)

        all_missing = [
            {"questionnaire_id": "m1", "responses": {"I1": None, "R2": None, "I3": None}},
        ]
        empty_report = audit_scale(all_missing, items=HAND_ITEMS)
        self.assertEqual(empty_report.status, "no_valid_questionnaires")
        self.assertIsNone(empty_report.coefficient)
        self.assertEqual(empty_report.item_covariance[0][0], None)
        assert_report_matches_reference(
            self,
            empty_report,
            reference_audit(all_missing, items=HAND_ITEMS),
        )

    def test_single_complete_questionnaire_has_undefined_sample_coefficient(self) -> None:
        records = [[1, 2], [3, 4]]
        report = audit_scale(records[:1], items=["A", "B"])
        reference = reference_audit(records[:1], items=["A", "B"])
        self.assertEqual(report.status, "insufficient_valid_questionnaires")
        self.assertIsNone(report.coefficient)
        self.assertEqual(report.item_covariance, [[None, None], [None, None]])
        self.assertEqual(report.population_item_covariance, [[0.0, 0.0], [0.0, 0.0]])
        assert_report_matches_reference(self, report, reference)


class ReverseIdentityAndRecoveryTest(unittest.TestCase):
    def test_reverse_identity_and_hand_computed_covariance(self) -> None:
        report = audit_scale(HAND_RECORDS, items=HAND_ITEMS)
        reference = reference_audit(HAND_RECORDS, items=HAND_ITEMS)

        self.assertEqual(report.reverse_item_ids, ["R2"])
        self.assertEqual(
            report.reverse_items[0],
            {
                "item_id": "R2",
                "version": "v2",
                "reverse": True,
                "scale_min": 1,
                "scale_max": 5,
                "transform": "min_plus_max_minus_raw",
            },
        )
        self.assertEqual(report.item_versions, {"I1": "default", "R2": "v2", "I3": "default"})
        self.assertEqual(
            report.item_covariance,
            [
                [2.5, 1.25, 2.5],
                [1.25, 0.7, 1.25],
                [2.5, 1.25, 2.5],
            ],
        )
        self.assertAlmostEqual(report.total_variance, 15.7, places=12)
        self.assertAlmostEqual(report.coefficient, 0.9554140127388535, places=12)
        self.assertEqual(report.reverse_transform_count, 5)
        self.assertEqual(report.reverse_identity_check_count, 15)
        assert_report_matches_reference(self, report, reference)

    def test_version_mismatch_is_an_error(self) -> None:
        records = [
            {
                "questionnaire_id": "q1",
                "responses": {"R2": 5},
                "item_versions": {"R2": "v1"},
            }
        ]
        with self.assertRaises(ItemVersionConflictError):
            audit_scale(records, items=[{"item_id": "R2", "version": "v2", "reverse": True}])

    def test_version_change_changes_identity_even_if_alpha_is_identical(self) -> None:
        items_v1 = [{"item_id": "R2", "version": "v1", "reverse": True}]
        items_v2 = [{"item_id": "R2", "version": "v2", "reverse": True}]
        records = [[5], [4], [3], [2]]
        v1 = audit_scale(records, items=items_v1)
        v2 = audit_scale(records, items=items_v2)

        self.assertEqual(v1.coefficient, v2.coefficient)
        self.assertIsNone(v1.coefficient)  # one item has no alpha
        self.assertNotEqual(
            report_identity_signature(v1),
            report_identity_signature(v2),
        )
        self.assertNotEqual(v1.identity_fingerprint, v2.identity_fingerprint)
        self.assertNotEqual(v1.item_versions, v2.item_versions)

        multi_items = [
            "A",
            {"item_id": "R", "version": "v1", "reverse": True},
            "C",
        ]
        multi_records = HAND_RECORDS
        versioned = audit_scale(multi_records, items=multi_items)
        recovered = audit_scale(
            multi_records,
            items=[
                "A",
                {"item_id": "R", "version": "v2", "reverse": True},
                "C",
            ],
        )
        self.assertAlmostEqual(versioned.coefficient, recovered.coefficient, places=14)
        self.assertNotEqual(
            report_identity_signature(versioned),
            report_identity_signature(recovered),
        )

    def test_reverse_flag_change_changes_covariance_identity(self) -> None:
        # Weakly related orientations make the two coefficients numerically
        # close in magnitude, but the recovered item meaning is different.
        records = [
            {"questionnaire_id": f"q{i}", "responses": {"A": a, "R": r}}
            for i, (a, r) in enumerate(
                [(1, 3), (2, 3), (3, 4), (4, 4), (5, 5), (6, 5)]
            )
        ]
        aligned = audit_scale(records, items=["A", {"item_id": "R", "reverse": False}])
        reversed_meaning = audit_scale(
            records,
            items=["A", {"item_id": "R", "reverse": True, "scale_min": 1, "scale_max": 6}],
        )
        self.assertNotEqual(aligned.reverse_item_ids, reversed_meaning.reverse_item_ids)
        self.assertNotEqual(
            report_identity_signature(aligned),
            report_identity_signature(reversed_meaning),
        )
        self.assertNotAlmostEqual(
            aligned.item_covariance[0][1],
            reversed_meaning.item_covariance[0][1],
            places=6,
        )

    def test_snapshot_restore_preserves_reverse_meaning_and_matches_whole_batch(self) -> None:
        shards = [HAND_RECORDS[:2], HAND_RECORDS[2:4], HAND_RECORDS[4:]]
        first = ScaleAuditor(HAND_ITEMS)
        first.feed_shard(shards[0])
        snapshot = first.snapshot()

        restored = ScaleAuditor.from_snapshot(snapshot)
        self.assertEqual(restored.catalog, first.catalog)
        restored.feed_shard(shards[1])
        restored.feed_shard(shards[2])
        recovered_report = restored.finish()
        whole_report = audit_shards(shards, items=HAND_ITEMS)
        reference = reference_audit(HAND_RECORDS, items=HAND_ITEMS)

        self.assertEqual(
            statistical_dict(recovered_report),
            statistical_dict(whole_report),
        )
        assert_report_matches_reference(self, recovered_report, reference)
        self.assertEqual(recovered_report.reverse_item_ids, ["R2"])
        self.assertEqual(recovered_report.item_versions["R2"], "v2")

        tampered = json.loads(json.dumps(snapshot))
        tampered["catalog"][1]["reverse"] = False
        verified_restore = ScaleAuditor.from_snapshot(snapshot, expected_items=HAND_ITEMS)
        self.assertEqual(verified_restore.catalog, first.catalog)
        altered_expected = [
            "I1",
            {"item_id": "R2", "version": "v3", "reverse": True},
            "I3",
        ]
        with self.assertRaises(ItemVersionConflictError):
            ScaleAuditor.from_snapshot(snapshot, expected_items=altered_expected)
        with self.assertRaises(AuditStateError):
            ScaleAuditor.from_snapshot(tampered)

    def test_conflicting_duplicate_questionnaire_is_rejected(self) -> None:
        records = [
            {"questionnaire_id": "q1", "responses": {"A": 1, "B": 2}},
            {"questionnaire_id": "q1", "responses": {"A": 2, "B": 2}},
        ]
        with self.assertRaises(DuplicateQuestionnaireError):
            audit_scale(records, items=["A", "B"])


class ShardAndDifferentialTest(unittest.TestCase):
    def test_shuffled_shards_and_chunk_sizes_match_whole_batch(self) -> None:
        rng = random.Random(20261212)
        items = [
            {"item_id": f"item_{j:02d}", "version": f"v{j % 3 + 1}", "reverse": j in {1, 4}}
            for j in range(6)
        ]
        item_ids = [spec["item_id"] for spec in items]
        records = []
        for i in range(80):
            scores = [rng.randint(1, 5) for _ in range(6)]
            records.append(
                {
                    "questionnaire_id": f"Q{i:04d}",
                    "responses": dict(zip(item_ids, scores)),
                    "item_versions": {
                        spec["item_id"]: spec["version"] for spec in items
                    },
                }
            )
        # Exact repeated questionnaires must collapse regardless of shard placement.
        records.extend([dict(records[3]), dict(records[17]), dict(records[3])])

        whole = audit_scale(records, items=items)
        reference = reference_audit(records, items=items)
        assert_report_matches_reference(self, whole, reference)

        for chunk_size in (1, 2, 3, 5, 7, 13, 100):
            with self.subTest(chunk_size=chunk_size):
                shards = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]
                result = audit_shards(shards, items=items)
                self.assertEqual(statistical_dict(result), statistical_dict(whole))
                assert_report_matches_reference(self, result, reference)

        cuts = sorted({0, len(records), *rng.sample(range(1, len(records)), 24)})
        ordered_shards = [records[start:end] for start, end in zip(cuts, cuts[1:])]
        shuffled_shards = ordered_shards.copy()
        rng.shuffle(shuffled_shards)
        ordered_shard_report = audit_shards(ordered_shards, items=items)
        shuffled = audit_shards(shuffled_shards, items=items)
        self.assertEqual(shuffled.to_dict(), ordered_shard_report.to_dict())

        with_empty = [
            [],
            ordered_shards[0],
            [],
            ordered_shards[1],
            [],
            *ordered_shards[2:],
            [],
        ]
        empty_result = audit_shards(with_empty, items=items)
        self.assertEqual(statistical_dict(empty_result), statistical_dict(whole))
        self.assertEqual(empty_result.shard_status["empty_shard_calls"], 4)

    def test_random_configurations_match_decimal_reference(self) -> None:
        rng = random.Random(41750073)
        for case in range(80):
            k = rng.randint(0, 10)
            n = rng.randint(0, 35)
            reverse_count = rng.randint(0, k) if k else 0
            reverse_positions = set(rng.sample(range(k), reverse_count))
            max_score = rng.choice([4, 5, 6, 7])
            items = []
            for j in range(k):
                spec = {
                    "item_id": f"I{j}",
                    "version": f"v{rng.randint(1, 4)}",
                    "reverse": j in reverse_positions,
                    "scale_min": 0,
                    "scale_max": max_score,
                }
                items.append(spec)

            records = []
            for i in range(n):
                scores = [rng.randint(0, max_score) for _ in range(k)]
                if rng.random() < 0.18 and k:
                    scores[rng.randrange(k)] = None
                records.append(
                    {
                        "questionnaire_id": f"Q{case}-{i}",
                        "responses": {f"I{j}": score for j, score in enumerate(scores)},
                    }
                )
            if n >= 4 and rng.random() < 0.8:
                records.append(dict(records[rng.randrange(n)]))

            with self.subTest(case=case, k=k, n=n):
                actual = audit_scale(records, items=items)
                expected = reference_audit(records, items=items)
                assert_report_matches_reference(self, actual, expected, tolerance=1e-11)

                shard_size = rng.randint(1, max(1, max(1, n // 3)))
                shards = [records[i : i + shard_size] for i in range(0, len(records), shard_size)]
                rng.shuffle(shards)
                chunked = audit_shards(shards, items=items)
                self.assertEqual(statistical_dict(chunked), statistical_dict(actual))

    def test_decimal_scores_use_high_precision_reference(self) -> None:
        rng = random.Random(99173)
        items = ["A", {"item_id": "R", "reverse": True, "scale_min": 0, "scale_max": 10}]
        records = []
        for i in range(60):
            a = round(rng.uniform(0, 10), 2)
            raw_r = round(rng.uniform(0, 10), 2)
            records.append({"questionnaire_id": f"d{i}", "responses": {"A": a, "R": raw_r}})
        actual = audit_scale(records, items=items)
        expected = reference_audit(records, items=items)
        self.assertEqual(actual.status, expected.status)
        assert_report_matches_reference(self, actual, expected, tolerance=1e-10)


class CliTest(unittest.TestCase):
    def test_json_stdin_reports_required_outputs(self) -> None:
        payload = {
            "items": HAND_ITEMS,
            "questionnaires": HAND_RECORDS,
        }
        completed = subprocess.run(
            [sys.executable, "-m", "scale_audit", "--format", "json"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["reverse_item_ids"], ["R2"])
        self.assertAlmostEqual(report["coefficient"], 0.9554140127388535, places=10)
        self.assertEqual(len(report["item_covariance"]), 3)
        self.assertEqual(report["valid_questionnaire_count"], 5)

    def test_csv_file_with_reverse_flag(self) -> None:
        csv_text = (
            "questionnaire_id,I1,R2,I3\n"
            "q1,1,5,3\n"
            "q2,2,4,4\n"
            "q3,3,4,5\n"
            "q4,4,3,6\n"
            "q5,5,3,7\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as handle:
            handle.write(csv_text)
            path = handle.name
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scale_audit",
                    path,
                    "--reverse-item",
                    "R2",
                ],
                text=True,
                capture_output=True,
                cwd=ROOT,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(report["reverse_item_ids"], ["R2"])
            self.assertAlmostEqual(report["coefficient"], 0.9554140127388535, places=10)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_cli_reports_identity_conflict_as_error(self) -> None:
        payload = {
            "items": [{"item_id": "R", "version": "v2", "reverse": True}],
            "questionnaires": [
                {"questionnaire_id": "q1", "responses": {"R": 5}, "item_versions": {"R": "v1"}}
            ],
        }
        completed = subprocess.run(
            [sys.executable, "-m", "scale_audit"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("version mismatch", completed.stderr)

    def test_jsonl_shard_envelopes(self) -> None:
        shards = [HAND_RECORDS[:2], HAND_RECORDS[2:4], HAND_RECORDS[4:]]
        lines = [
            json.dumps({"items": HAND_ITEMS, "questionnaires": shard}, ensure_ascii=False)
            for shard in shards
        ]
        completed = subprocess.run(
            [sys.executable, "-m", "scale_audit", "--format", "jsonl"],
            input="\n".join(lines) + "\n",
            text=True,
            capture_output=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["reverse_item_ids"], ["R2"])
        self.assertAlmostEqual(report["coefficient"], 0.9554140127388535, places=10)
        self.assertEqual(report["valid_questionnaire_count"], 5)
        self.assertEqual(report["shard_status"]["shard_calls"], 3)


if __name__ == "__main__":
    unittest.main()
