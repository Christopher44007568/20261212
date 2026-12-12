import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TEST_DIR))

from direction_audit import DirectionAuditor, audit_directions, normalize_angle
from reference import decimal_circular_reference


def circular_angle_difference(actual: float, expected: float) -> float:
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


class NormalizationTests(unittest.TestCase):
    def test_degree_wrap_and_zero(self) -> None:
        self.assertEqual(normalize_angle(0), 0.0)
        self.assertEqual(normalize_angle(-0.0), 0.0)
        self.assertEqual(normalize_angle(360), 0.0)
        self.assertEqual(normalize_angle(-90), 270.0)
        self.assertAlmostEqual(normalize_angle(370), 10.0, places=12)
        self.assertAlmostEqual(normalize_angle(-350), 10.0, places=12)
        self.assertAlmostEqual(normalize_angle(720 + 37), 37.0, places=12)

    def test_radian_unit(self) -> None:
        self.assertAlmostEqual(normalize_angle(0.0, "radian"), 0.0, places=12)
        self.assertAlmostEqual(
            normalize_angle(math.pi / 2.0, "radian"), 90.0, places=12
        )
        self.assertAlmostEqual(
            normalize_angle(math.pi, "radian"), 180.0, places=12
        )
        self.assertAlmostEqual(
            normalize_angle(3.0 * math.pi / 2.0, "radian"), 270.0, places=12
        )

    def test_invalid_angles(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                normalize_angle(bad)
        with self.assertRaises(ValueError):
            normalize_angle("not-an-angle")


class RequiredEdgeCaseTests(unittest.TestCase):
    def test_empty_angles(self) -> None:
        report = audit_directions([])
        self.assertEqual(report["status"], "empty")
        self.assertEqual(report["valid_angle_count"], 0)
        self.assertEqual(report["invalid_angle_count"], 0)
        self.assertEqual(report["bucket_count"], 0)
        self.assertIsNone(report["concentration"])
        self.assertIsNone(report["primary_direction_degrees"])
        self.assertEqual(report["uniformity"]["label"], "unknown")
        self.assertIsNone(report["uniformity"]["is_uniform"])
        self.assertEqual(report["cross_zero_boundary"]["state"], "empty")

    def test_single_point(self) -> None:
        report = audit_directions([370])
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["valid_angle_count"], 1)
        self.assertEqual(report["bucket_count"], 1)
        self.assertAlmostEqual(report["concentration"], 1.0, places=12)
        self.assertAlmostEqual(
            report["primary_direction_degrees"], 10.0, places=10
        )
        self.assertFalse(report["uniformity"]["is_uniform"])
        self.assertEqual(report["mode_tie_state"], "none")

    def test_all_identical_and_duplicate_directions(self) -> None:
        report = audit_directions([45, 45.0, 405, "45"])
        self.assertEqual(report["valid_angle_count"], 4)
        self.assertEqual(report["bucket_count"], 1)
        self.assertEqual(report["primary_candidate_count"], 1)
        self.assertAlmostEqual(report["concentration"], 1.0, places=12)
        self.assertAlmostEqual(
            report["primary_direction_degrees"], 45.0, places=12
        )
        self.assertEqual(report["primary_directions"], [45.0])
        self.assertFalse(report["uniformity"]["is_uniform"])

    def test_cross_zero_sector_is_one_primary_direction(self) -> None:
        angles = [
            350.0,
            350.0,
            355.0,
            355.0,
            0.0,
            0.0,
            5.0,
            5.0,
            10.0,
            10.0,
        ]
        report = audit_directions(angles)
        boundary = report["cross_zero_boundary"]

        self.assertEqual(report["bucket_count"], 5)
        self.assertTrue(boundary["crosses_zero"])
        self.assertEqual(boundary["state"], "crosses_zero")
        self.assertAlmostEqual(boundary["sector_start_degrees"], 350.0, places=10)
        self.assertAlmostEqual(boundary["sector_end_degrees"], 10.0, places=10)
        self.assertAlmostEqual(boundary["sector_span_degrees"], 20.0, places=10)
        self.assertAlmostEqual(
            report["primary_direction_degrees"], 0.0, places=9
        )
        self.assertEqual(len(report["primary_directions"]), 1)
        self.assertEqual(report["primary_directions"][0], 0.0)
        self.assertFalse(report["uniformity"]["is_uniform"])

    def test_tail_sector_near_360_is_not_lost(self) -> None:
        angles = [358.0, 359.0, 359.9, 359.99]
        report = audit_directions(angles)
        boundary = report["cross_zero_boundary"]

        self.assertEqual(report["valid_angle_count"], 4)
        self.assertEqual(report["bucket_count"], 4)
        self.assertAlmostEqual(
            boundary["highest_direction_degrees"], 359.99, places=10
        )
        self.assertAlmostEqual(boundary["sector_end_degrees"], 359.99, places=10)
        self.assertLessEqual(boundary["tail_distance_to_zero_degrees"], 0.02)
        self.assertIn(359.99, report["mode_candidates_degrees"])
        primary = report["primary_direction_degrees"]
        self.assertIsNotNone(primary)
        self.assertGreater(primary, 358.0)
        self.assertLess(primary, 360.0)

    def test_exact_tie_and_near_tie_have_distinct_states(self) -> None:
        exact = audit_directions([0, 0, 180, 180])
        near = audit_directions([0] * 100 + [180] * 99)
        cross_tie = audit_directions([359, 359, 1, 1])

        self.assertEqual(exact["mode_tie_state"], "exact")
        self.assertEqual(exact["primary_tie_state"], "exact")
        self.assertIsNone(exact["primary_direction_degrees"])
        self.assertEqual(exact["primary_directions"], [0.0, 180.0])

        self.assertEqual(near["mode_tie_state"], "near")
        self.assertEqual(near["primary_tie_state"], "near")
        self.assertAlmostEqual(near["primary_direction_degrees"], 0.0, places=9)

        self.assertEqual(cross_tie["mode_tie_state"], "exact")
        self.assertEqual(cross_tie["primary_tie_state"], "merged_exact_buckets")
        self.assertTrue(cross_tie["cross_zero_boundary"]["crosses_zero"])
        self.assertAlmostEqual(
            cross_tie["primary_direction_degrees"], 0.0, places=9
        )
        self.assertNotEqual(exact["primary_tie_state"], near["primary_tie_state"])

    def test_invalid_values_are_counted_not_treated_as_zero(self) -> None:
        report = audit_directions(
            [10.0, float("nan"), float("inf"), float("-inf"), "bad", None]
        )
        self.assertEqual(report["valid_angle_count"], 1)
        self.assertEqual(report["invalid_angle_count"], 5)
        self.assertEqual(report["observed_angle_count"], 6)
        self.assertEqual(report["status"], "ok_with_invalid_angles")
        self.assertAlmostEqual(report["primary_direction_degrees"], 10.0, places=12)
        self.assertEqual(report["bucket_count"], 1)


class RotationInvarianceTests(unittest.TestCase):
    def test_uniformity_and_concentration_are_rotation_invariant(self) -> None:
        clustered = [350, 355, 0, 0, 5, 10, 10]
        rotated_cluster = [(angle + 352.5) % 360.0 for angle in clustered]
        original = audit_directions(clustered)
        rotated = audit_directions(rotated_cluster)

        self.assertAlmostEqual(
            original["concentration"], rotated["concentration"], places=10
        )
        self.assertEqual(
            original["uniformity"]["label"], rotated["uniformity"]["label"]
        )
        self.assertEqual(
            original["uniformity"]["is_uniform"],
            rotated["uniformity"]["is_uniform"],
        )
        self.assertFalse(original["uniformity"]["is_uniform"])
        expected_rotated_primary = (
            original["primary_direction_degrees"] + 352.5
        ) % 360.0
        self.assertLess(
            circular_angle_difference(
                rotated["primary_direction_degrees"], expected_rotated_primary
            ),
            1e-8,
        )

        uniform = [i * 360.0 / 37.0 for i in range(37)]
        rotated_uniform = [(angle + 123.456) % 360.0 for angle in uniform]
        uniform_report = audit_directions(uniform)
        rotated_uniform_report = audit_directions(rotated_uniform)
        self.assertFalse(
            uniform_report["cross_zero_boundary"]["crosses_zero"]
        )
        self.assertEqual(
            uniform_report["uniformity"]["label"],
            rotated_uniform_report["uniformity"]["label"],
        )
        self.assertAlmostEqual(
            uniform_report["concentration"],
            rotated_uniform_report["concentration"],
            places=12,
        )


class ShardMergeTests(unittest.TestCase):
    def _assert_same_audit(self, left: dict, right: dict) -> None:
        self.assertEqual(left["valid_angle_count"], right["valid_angle_count"])
        self.assertEqual(left["invalid_angle_count"], right["invalid_angle_count"])
        self.assertEqual(left["bucket_count"], right["bucket_count"])
        self.assertEqual(left["concentration"], right["concentration"])
        self.assertEqual(left["mean_direction_degrees"], right["mean_direction_degrees"])
        self.assertEqual(
            left["cross_zero_boundary"], right["cross_zero_boundary"]
        )
        self.assertEqual(left["uniformity"], right["uniformity"])

    def test_contiguous_and_interleaved_shards_match_full_batch(self) -> None:
        angles = [
            (i * 0.000137 + (i % 7) * 0.03) % 360.0
            for i in range(5000)
        ]
        angles.extend([350.0, 355.0, 0.0, 5.0, 10.0])
        expected = audit_directions(angles)

        shard_count = 8
        contiguous = DirectionAuditor()
        for index in range(shard_count):
            start = index * len(angles) // shard_count
            end = (index + 1) * len(angles) // shard_count
            shard = DirectionAuditor()
            shard.add_many(angles[start:end])
            contiguous.merge(shard)
        self._assert_same_audit(contiguous.audit(), expected)

        interleaved = DirectionAuditor()
        shards = [DirectionAuditor() for _ in range(shard_count)]
        for index, angle in enumerate(angles):
            shards[index % shard_count].add(angle)
        for shard in shards:
            interleaved.merge(shard)
        self._assert_same_audit(interleaved.audit(), expected)

    def test_incremental_add_matches_one_batch(self) -> None:
        angles = [359.5, 359.9, 0.1, 0.2, 12.5, 180.0, 180.0]
        incremental = DirectionAuditor()
        for angle in angles:
            incremental.add(angle)
        self._assert_same_audit(incremental.audit(), audit_directions(angles))


class HighPrecisionReferenceTests(unittest.TestCase):
    def test_production_matches_decimal_oracle(self) -> None:
        cases = [
            [0.0],
            [45.0, 45.0, 405.0],
            [350.0, 355.0, 0.0, 5.0, 10.0],
            [350.0] * 12 + [355.0] * 18 + [0.0] * 20 + [5.0] * 18 + [10.0] * 12,
            [10.0, 20.0, 30.0],
            [(i * 37.0) % 360.0 for i in range(64)],
            [(i * 360.0 / 101.0) % 360.0 for i in range(101)],
        ]
        for angles in cases:
            report = audit_directions(angles)
            reference = decimal_circular_reference(angles)
            self.assertAlmostEqual(
                report["concentration"],
                float(reference["resultant_length"]),
                places=10,
                msg=f"concentration mismatch for {angles[:8]}",
            )
            expected_mean = float(reference["mean_direction_degrees"])
            actual_mean = report["mean_direction_degrees"]
            if actual_mean is None:
                self.assertLess(float(reference["resultant_length"]), 1e-10)
            else:
                self.assertLess(
                    circular_angle_difference(actual_mean, expected_mean),
                    1e-8,
                    msg=f"mean mismatch {actual_mean} vs {expected_mean}",
                )


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp.name)
        self.env = os.environ.copy()
        self.env["PYTHONPATH"] = str(ROOT) + os.pathsep + self.env.get("PYTHONPATH", "")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_cli(self, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "direction_audit", *args],
            cwd=ROOT,
            env=self.env,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=30,
        )

    def test_json_stdin_output(self) -> None:
        result = self.run_cli(input_text=json.dumps([350, 355, 0, 5, 10]))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["valid_angle_count"], 5)
        self.assertTrue(report["cross_zero_boundary"]["crosses_zero"])
        self.assertAlmostEqual(report["primary_direction_degrees"], 0.0, places=8)

        object_result = self.run_cli(
            input_text=json.dumps(
                [
                    {"angle": 350},
                    {"direction": 355},
                    {"bearing": 0},
                    {"heading": 5},
                    {"degrees": 10},
                ]
            )
        )
        self.assertEqual(object_result.returncode, 0, object_result.stderr)
        object_report = json.loads(object_result.stdout)
        self.assertEqual(object_report["valid_angle_count"], 5)
        self.assertTrue(object_report["cross_zero_boundary"]["crosses_zero"])

    def test_jsonl_and_csv_files(self) -> None:
        jsonl_path = self.temp_path / "angles.jsonl"
        jsonl_path.write_text(
            "\n".join(
                [
                    json.dumps({"angle": 350}),
                    json.dumps({"direction": 355}),
                    json.dumps({"bearing": 0}),
                    json.dumps({"heading": 5}),
                    json.dumps({"degrees": 10}),
                ]
            ),
            encoding="utf-8",
        )
        jsonl_result = self.run_cli(str(jsonl_path))
        self.assertEqual(jsonl_result.returncode, 0, jsonl_result.stderr)
        jsonl_report = json.loads(jsonl_result.stdout)
        self.assertEqual(jsonl_report["valid_angle_count"], 5)
        self.assertTrue(jsonl_report["cross_zero_boundary"]["crosses_zero"])

        csv_path = self.temp_path / "angles.csv"
        csv_path.write_text("angle,source\n350,a\n355,b\n0,c\n5,d\n10,e\n", encoding="utf-8")
        output_path = self.temp_path / "report.json"
        csv_result = self.run_cli(str(csv_path), "--output", str(output_path), "--pretty")
        self.assertEqual(csv_result.returncode, 0, csv_result.stderr)
        report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(report["valid_angle_count"], 5)
        self.assertTrue(report["cross_zero_boundary"]["crosses_zero"])
        self.assertIn("cross_zero_boundary", csv_result.stdout)

    def test_missing_file_returns_error_code(self) -> None:
        missing = self.temp_path / "does-not-exist.json"
        result = self.run_cli(str(missing))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("input_error", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
