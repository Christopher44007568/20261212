from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gmm_responsibility import (
    GMMEngine,
    compute_responsibilities,
    compute_shards,
    run_em,
    run_em_shards,
    update_model,
)
from gmm_responsibility.reference import decimal_responsibilities

ROOT = Path(__file__).resolve().parents[1]


def assert_close(test: unittest.TestCase, actual, expected, tolerance=1e-9) -> None:
    if isinstance(expected, (list, tuple)):
        test.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            assert_close(test, left, right, tolerance)
    else:
        test.assertLessEqual(abs(float(actual) - float(expected)), tolerance)


class ResponsibilityTests(unittest.TestCase):
    def test_tiny_variance_matches_decimal_reference(self) -> None:
        components = [
            {
                "id": "wide",
                "weight": 0.4,
                "mean": [0.0, 0.0],
                "covariance": [1.0, 0.1, 0.1, 0.5],
            },
            {
                "id": "tiny",
                "weight": 0.6,
                "mean": [1e-150, 0.0],
                "variance": 1e-300,
            },
        ]
        samples = [
            {"id": "s0", "x": [0.5e-150, 0.0]},
            {"id": "s1", "x": [0.0, 1.0]},
            {"id": "s2", "x": [0.5e-150, 0.0]},
        ]
        reference = decimal_responsibilities(samples, components)
        for backend in ("native", "python"):
            with self.subTest(backend=backend):
                result = compute_responsibilities(samples, components, backend=backend)
                assert_close(
                    self,
                    result.responsibilities.tolist(),
                    reference["responsibilities"],
                    1e-12,
                )
                assert_close(self, [c.stats.n for c in result.components], reference["stats_n"])
                for component, expected_stats in zip(result.components, reference["stats_sum_x"]):
                    assert_close(self, component.stats.sum_x, expected_stats)
                for component, expected_stats in zip(result.components, reference["stats_sum_xx"]):
                    assert_close(self, component.stats.sum_xx, expected_stats)
                self.assertEqual(result.assignments, reference["assignments"])
                self.assertGreater(result.responsibilities[0][0], 0.0)
                for row in result.responsibilities:
                    self.assertLessEqual(abs(math.fsum(row) - 1.0), 1e-15)

    def test_duplicate_samples_and_exact_ties_keep_identity(self) -> None:
        components = [
            {"id": "z", "weight": 0.5, "mean": [0.0], "variance": 1.0},
            {"id": "a", "weight": 0.5, "mean": [0.0], "variance": 1.0},
        ]
        samples = [
            {"id": "sample-2", "x": [0.0]},
            {"id": "sample-1", "x": [0.0]},
            {"id": "sample-3", "x": [0.0]},
        ]
        result = compute_responsibilities(samples, components, backend="native")
        assert_close(self, result.responsibilities.tolist(), [[0.5, 0.5]] * 3, 0.0)
        self.assertEqual(result.assignment_ids, ["a", "a", "a"])
        self.assertEqual([component.id for component in result.components], ["z", "a"])
        assert_close(self, [component.stats.n for component in result.components], [1.5, 1.5], 1e-15)
        with self.assertRaises(ValueError):
            compute_responsibilities(
                [
                    {"id": "same", "x": [0.0]},
                    {"id": "same", "x": [1.0]},
                ],
                components,
                backend="native",
            )

    def test_empty_component_never_reuses_old_statistics(self) -> None:
        model = [
            {"id": "active", "weight": 1.0 - 1e-9, "mean": [0.0], "variance": 1.0},
            {"id": "empty", "weight": 1e-9, "mean": [100.0], "variance": 1e-300},
        ]
        first = compute_responsibilities(
            [{"id": "old", "x": [0.0]}], model, backend="native"
        )
        empty = first.components[1]
        self.assertTrue(empty.empty)
        self.assertEqual(empty.stats.n, 0.0)
        self.assertEqual(empty.stats.sum_x, [0.0])
        updated = update_model(model, first)
        self.assertEqual(updated[1].mean, [100.0])
        self.assertGreater(updated[1].weight, 0.0)

        recovered = compute_responsibilities(
            [{"id": "new", "x": [100.0]}], updated, backend="native"
        )
        component = recovered.components[1]
        self.assertFalse(component.empty)
        self.assertEqual(component.stats.n, 1.0)
        assert_close(self, component.stats.sum_x, [100.0], 1e-12)
        self.assertEqual(recovered.assignments, [1])

    def test_stateful_engine_marks_recovery_across_batches(self) -> None:
        engine = GMMEngine(
            [
                {"id": "active", "weight": 1.0 - 1e-9, "mean": [0.0], "variance": 1.0},
                {"id": "empty", "weight": 1e-9, "mean": [100.0], "variance": 1e-300},
            ],
            backend="native",
        )
        first = engine.fit([{"id": "old", "x": [0.0]}], iterations=1)
        self.assertTrue(first.final_estep.components[1].empty)
        second = engine.fit([{"id": "new", "x": [100.0]}], iterations=1)
        recovered = second.final_estep.components[1]
        self.assertFalse(recovered.empty)
        self.assertTrue(recovered.recovered)
        self.assertEqual(recovered.stats.n, 1.0)
        assert_close(self, recovered.stats.sum_x, [100.0], 1e-12)

    def test_shard_reordering_preserves_mapping_and_statistics(self) -> None:
        components = [
            {"id": "c0", "weight": 0.3, "mean": [-1.0], "variance": 0.7},
            {"id": "c1", "weight": 0.3, "mean": [0.5], "variance": 0.2},
            {"id": "c2", "weight": 0.4, "mean": [2.0], "variance": 1.5},
        ]
        samples = [
            {"id": f"s{index:03d}", "x": [((index * 37) % 17 - 8) / 3.0]}
            for index in range(24)
        ]
        expected = compute_responsibilities(samples, components, backend="native")
        expected_rows = {
            sample_id: expected.responsibilities[index]
            for index, sample_id in enumerate(expected.sample_ids)
        }
        expected_assignments = dict(zip(expected.sample_ids, expected.assignment_ids))

        shards = [
            {"id": "left", "samples": samples[:9]},
            {"id": "middle", "samples": samples[9:17]},
            {"id": "right", "samples": samples[17:]},
        ]
        randomizer = random.Random(7)
        for _attempt in range(8):
            randomizer.shuffle(shards)
            merged = compute_shards(shards, components, backend="native")
            for index, sample_id in enumerate(merged.sample_ids):
                assert_close(self, merged.responsibilities[index], expected_rows[sample_id], 1e-14)
                self.assertEqual(merged.assignment_ids[index], expected_assignments[sample_id])
            assert_close(
                self,
                [component.stats.n for component in merged.components],
                [component.stats.n for component in expected.components],
                1e-13,
            )
            for actual, wanted in zip(merged.components, expected.components):
                assert_close(self, actual.stats.sum_x, wanted.stats.sum_x, 1e-13)
                assert_close(self, actual.stats.sum_xx, wanted.stats.sum_xx, 1e-13)

        alternate = compute_shards(
            [
                {"id": "odd", "samples": samples[1::2]},
                {"id": "even", "samples": samples[::2]},
            ],
            components,
            backend="native",
        )
        self.assertEqual(
            dict(zip(alternate.sample_ids, alternate.assignment_ids)),
            expected_assignments,
        )
        for index, sample_id in enumerate(alternate.sample_ids):
            assert_close(self, alternate.responsibilities[index], expected_rows[sample_id], 1e-14)

    def test_update_trajectory_preserves_identity(self) -> None:
        components = [
            {"id": "left", "weight": 0.5, "mean": [-1.0], "variance": 1.0},
            {"id": "right", "weight": 0.5, "mean": [1.0], "variance": 1.0},
        ]
        samples = [
            {"id": "a", "x": [-1.1]},
            {"id": "b", "x": [-0.9]},
            {"id": "c", "x": [1.05]},
            {"id": "d", "x": [0.95]},
        ]
        trajectory = run_em(samples, components, iterations=4, backend="native")
        self.assertEqual(len(trajectory.steps), 4)
        for step in trajectory.steps:
            self.assertEqual(step.component_ids, ["left", "right"])
            self.assertLessEqual(abs(math.fsum(step.weights_after) - 1.0), 1e-15)
            for component in step.estep.components:
                if component.empty:
                    self.assertEqual(component.stats.n, 0.0)
        self.assertEqual(trajectory.final_estep.assignment_ids, ["left", "left", "right", "right"])
        self.assertEqual([component.id for component in trajectory.final_model], ["left", "right"])

    def test_distributed_em_is_shard_order_invariant(self) -> None:
        components = [
            {"id": "left", "weight": 0.5, "mean": [-1.0], "variance": 1.0},
            {"id": "right", "weight": 0.5, "mean": [1.0], "variance": 1.0},
        ]
        samples = [
            {"id": "a", "x": [-1.2]},
            {"id": "b", "x": [-0.7]},
            {"id": "c", "x": [0.8]},
            {"id": "d", "x": [1.3]},
            {"id": "e", "x": [0.0]},
        ]
        shards = [
            {"id": "w3", "samples": [samples[4]]},
            {"id": "w1", "samples": samples[:2]},
            {"id": "w2", "samples": samples[2:4]},
        ]
        expected = run_em_shards(shards, components, iterations=3, backend="native")
        randomizer = random.Random(11)
        for _attempt in range(6):
            randomizer.shuffle(shards)
            actual = run_em_shards(shards, components, iterations=3, backend="native")
            assert_close(
                self,
                actual.final_estep.responsibilities.tolist(),
                expected.final_estep.responsibilities.tolist(),
                1e-14,
            )
            self.assertEqual(
                actual.final_estep.assignment_ids,
                expected.final_estep.assignment_ids,
            )
            for left, right in zip(actual.final_model, expected.final_model):
                self.assertEqual(left.id, right.id)
                assert_close(self, left.mean, right.mean, 1e-14)
                assert_close(self, left.covariance, right.covariance, 1e-14)


class ContractTests(unittest.TestCase):
    def test_native_throughput_and_scratch_contract(self) -> None:
        binary = ROOT / "build" / "gmm_bench"
        if not binary.is_file():
            self.skipTest("native benchmark has not been built")
        completed = subprocess.run(
            [str(binary), "--samples", "1000000", "--components", "4", "--dim", "1"],
            check=True,
            text=True,
            capture_output=True,
        )
        report = json.loads(completed.stdout)
        self.assertGreaterEqual(report["pairs_per_second"], 1_000_000.0)
        self.assertLess(report["scratch_ratio"], 0.20)
        self.assertEqual(report["pairs"], 4_000_000)

    def test_cli_emits_trajectory_and_stats(self) -> None:
        payload = {
            "components": [
                {"id": "a", "weight": 0.5, "mean": [0.0], "variance": 1.0},
                {"id": "b", "weight": 0.5, "mean": [2.0], "variance": 1.0},
            ],
            "samples": [
                {"id": "s0", "x": [0.0]},
                {"id": "s1", "x": [2.0]},
            ],
            "iterations": 2,
            "backend": "native",
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gmm_responsibility",
                    str(input_path),
                    "-o",
                    str(output_path),
                    "--no-responsibilities",
                ],
                check=True,
                env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
            )
            result = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result["schema"], "gmm-trajectory-v1")
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual(result["final_estep"]["component_ids"], ["a", "b"])
        self.assertEqual(
            result["final_estep"]["components"][0]["id"],
            result["final_estep"]["components"][0]["identity"],
        )


if __name__ == "__main__":
    unittest.main()
