import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dcor_audit.core import compute_distance_correlation, compute_python_kernel, normalize_pair
from dcor_audit.errors import DimensionMismatchError
from dcor_audit.invariants import orthogonal_matrix, rotate_rows, run_invariant_suite
from dcor_audit.reference import reference_distance_correlation
from dcor_audit.sharding import DistanceCorrelationAuditor

ROOT = Path(__file__).resolve().parents[1]


def parabola(n=32):
    values = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    x = [[value, value * value] for value in values]
    y = [[value * value + 0.05 * math.sin(10.0 * value)] for value in values]
    return x, y


class DistanceCorrelationTests(unittest.TestCase):
    def test_known_nonlinear_matches_high_precision(self):
        x, y = parabola()
        result = compute_distance_correlation(x, y, threads=1)
        reference = reference_distance_correlation(x, y)
        self.assertLess(abs(result.distance_correlation - reference["distance_correlation"]), 1e-12)
        self.assertAlmostEqual(result.distance_correlation, 0.6767762497638838, places=12)
        self.assertEqual(result.dimension_identity.identity, "x2_y1")
        self.assertIsNone(result.first_inconsistent_sample)

    def test_rotation_scale_and_permutation_invariance(self):
        x, y = parabola(24)
        base = compute_distance_correlation(x, y, threads=1).distance_correlation
        matrix = orthogonal_matrix(50070, 2)
        rotated = compute_distance_correlation(rotate_rows(x, matrix), y, threads=1)
        self.assertLess(abs(rotated.distance_correlation - base), 1e-10)

        for factor in (1e-9, 0.37, 7.0, 1e9):
            scaled_x = [[value * factor for value in row] for row in x]
            scaled_y = [[value * factor for value in row] for row in y]
            scaled = compute_distance_correlation(scaled_x, scaled_y, threads=1)
            self.assertLess(abs(scaled.distance_correlation - base), 1e-10, msg=factor)

        permutation = list(reversed(range(len(x))))
        perm_x = [x[i] for i in permutation]
        perm_y = [y[i] for i in permutation]
        permuted = compute_distance_correlation(perm_x, perm_y, threads=1)
        self.assertLess(abs(permuted.distance_correlation - base), 1e-12)

    def test_invariant_suite_reports_all_checks(self):
        x, y = parabola(20)
        report = run_invariant_suite(x, y, tolerance=1e-9, shard_sizes=(9, 11), threads=1)
        self.assertTrue(report["passed"], msg=json.dumps(report["first_failed_check"], ensure_ascii=False, indent=2))
        names = {check["name"] for check in report["checks"]}
        self.assertIn("coordinate_rotation_invariance", names)
        self.assertIn("uniform_scale_invariance_x1e-09", names)
        self.assertIn("out_of_order_shard_merge_parity", names)
        self.assertIn("all_shard_tail_samples_retained", names)

    def test_edge_contracts(self):
        empty = compute_distance_correlation([], [])
        self.assertEqual(empty.status, "empty")
        self.assertEqual(empty.valid_sample_count, 0)
        self.assertEqual(empty.distance_correlation, 0.0)
        self.assertFalse(empty.estimable)
        self.assertEqual(empty.dimension_identity.identity, "x0_y0")

        single = compute_distance_correlation([[1.0, 2.0, 3.0]], [[4.0, 5.0]])
        self.assertEqual(single.status, "insufficient_samples")
        self.assertEqual(single.valid_sample_count, 1)
        self.assertEqual(single.dimension_identity.identity, "x3_y2")

        constant_x = compute_distance_correlation([[1.0, 2.0]] * 4, [[0.0], [1.0], [2.0], [3.0]])
        self.assertEqual(constant_x.status, "x_constant")
        self.assertFalse(constant_x.estimable)
        self.assertTrue(constant_x.zero_dependence)

        constant_y = compute_distance_correlation([[0.0], [1.0], [2.0], [3.0]], [[7.0, 9.0]] * 4)
        self.assertEqual(constant_y.status, "y_constant")

    def test_repeated_rows_and_duplicate_vectors(self):
        x, y = parabola(10)
        base = compute_distance_correlation(x, y, threads=1).distance_correlation
        repeated_x = [row for row in x for _ in range(3)]
        repeated_y = [row for row in y for _ in range(3)]
        repeated = compute_distance_correlation(repeated_x, repeated_y, threads=1)
        self.assertEqual(repeated.valid_sample_count, 30)
        self.assertLess(abs(repeated.distance_correlation - base), 1e-11)

    def test_ragged_dimension_reports_first_sample(self):
        with self.assertRaises(DimensionMismatchError) as context:
            compute_distance_correlation([[1.0, 2.0], [3.0]], [[1.0], [2.0]])
        mismatch = context.exception.first_inconsistent_sample
        self.assertEqual(mismatch["index"], 1)
        self.assertEqual(mismatch["side"], "x")

    def test_shuffled_shards_keep_tail_and_reject_dimension_merge(self):
        x, y = parabola(37)
        whole = compute_distance_correlation(x, y, threads=1).distance_correlation
        shards = [
            {"shard_id": "tail", "x": x[36:37], "y": y[36:37]},
            {"shard_id": "middle", "x": x[16:36], "y": y[16:36]},
            {"shard_id": "empty", "x": [], "y": [], "x_dimension": 2, "y_dimension": 1},
            {"shard_id": "head", "x": x[:16], "y": y[:16]},
        ]
        auditor = DistanceCorrelationAuditor(threads=1)
        auditor.add_shards(shards)
        merged = auditor.finish()
        self.assertEqual(merged.valid_sample_count, 37)
        self.assertLess(abs(merged.distance_correlation - whole), 1e-12)
        sharding = merged.statistics["sharding"]
        self.assertEqual(sharding["empty_shard_ids"], ["empty"])
        self.assertTrue(any(r["shard_id"] == "tail" and r["sample_count"] == 1 for r in sharding["shard_receipts"]))

        bad = DistanceCorrelationAuditor()
        bad.add_shard({"x": [[0.0, 1.0]], "y": [[0.0]]})
        with self.assertRaises(DimensionMismatchError) as context:
            bad.add_shard({"x": [[0.0, 1.0, 2.0]], "y": [[0.0]]})
        self.assertEqual(context.exception.first_inconsistent_sample["reason"], "dimension_identity_conflict")

    def test_native_and_python_kernels_agree(self):
        x, y = parabola(12)
        pair = normalize_pair(x, y)
        python_stats = compute_python_kernel(pair)
        native = compute_distance_correlation(x, y, backend="native", threads=1)
        self.assertLess(abs(native.statistics["cross_centered_sum"] - python_stats["cross_sum"]) / max(1, abs(python_stats["cross_sum"])), 1e-10)
        self.assertTrue(math.isfinite(native.distance_correlation))

    def test_result_is_json_serializable(self):
        x, y = parabola(8)
        report = compute_distance_correlation(x, y).to_dict()
        encoded = json.dumps(report, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["schema"], "dcor-audit-result/v1")
        self.assertFalse(decoded["workspace"]["distance_matrix_allocated"])

    def test_cli_compute(self):
        x, y = parabola(12)
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory) / "job.json"
            output = Path(directory) / "out.json"
            job.write_text(json.dumps({"x": x, "y": y}), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "dcor_audit", "compute", "--input", str(job), "--output", str(output)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, msg=completed.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            direct = compute_distance_correlation(x, y)
            self.assertAlmostEqual(report["distance_correlation"], direct.distance_correlation, places=14)


if __name__ == "__main__":
    unittest.main()
