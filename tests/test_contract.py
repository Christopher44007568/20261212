"""Contract tests for monotonic calibration and recovery."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monotonic_calibration import (  # noqa: E402
    MonotonicCalibrationSession,
    fit_monotonic,
)
from monotonic_calibration.pava import PavaEngine  # noqa: E402


def exact_pava(
    x: list[float],
    y: list[float],
    w: list[float] | None = None,
    *,
    merge_equal: bool = True,
) -> tuple[list[float], list[tuple[int, int]]]:
    """Exact rational PAVA for binary64 input values."""
    n = len(x)
    weights = [Fraction(1.0) if weight is None else Fraction(weight) for weight in (w or [1.0] * n)]
    targets = [Fraction(value) for value in y]

    starts: list[int] = []
    ends: list[int] = []
    weight_sums: list[Fraction] = []
    target_sums: list[Fraction] = []

    for i in range(n):
        starts.append(i)
        ends.append(i)
        weight_sums.append(weights[i])
        target_sums.append(weights[i] * targets[i])

        while len(starts) >= 2:
            left = len(starts) - 2
            right = left + 1
            left_mean = target_sums[left] / weight_sums[left]
            right_mean = target_sums[right] / weight_sums[right]
            should_merge = (
                left_mean >= right_mean if merge_equal else left_mean > right_mean
            )
            if not should_merge:
                break

            ends[left] = ends[right]
            weight_sums[left] += weight_sums[right]
            target_sums[left] += target_sums[right]
            del starts[right]
            del ends[right]
            del weight_sums[right]
            del target_sums[right]

    fitted = [0.0] * n
    boundaries: list[tuple[int, int]] = []
    for start, end, weight_sum, target_sum in zip(
        starts, ends, weight_sums, target_sums
    ):
        value = float(target_sum / weight_sum)
        boundaries.append((start, end))
        for index in range(start, end + 1):
            fitted[index] = value
    return fitted, boundaries


def run_chunked(
    x: list[float],
    y: list[float],
    w: list[float] | None,
    chunk_sizes: list[int],
    *,
    recover_after: int | None = None,
    checkpoint_file: Path | None = None,
) -> object:
    session = MonotonicCalibrationSession(job_id="contract-test")
    offset = 0
    for chunk_index, size in enumerate(chunk_sizes):
        end = min(len(x), offset + size)
        if size > 0:
            session.add_batch(
                x[offset:end],
                y[offset:end],
                None if w is None else w[offset:end],
                source_id=f"shard-{chunk_index}",
                batch_id=f"batch-{chunk_index:03d}",
            )
        offset = end

        if recover_after == chunk_index:
            checkpoint = session.suspend(f"crash-after-chunk-{chunk_index}")
            if checkpoint_file is not None:
                checkpoint_file.write_text(
                    json.dumps(checkpoint), encoding="utf-8"
                )
                session = MonotonicCalibrationSession.load_checkpoint(
                    checkpoint_file
                )
            else:
                session = MonotonicCalibrationSession.from_checkpoint(checkpoint)

    return session.finish()


def segment_signature(fit: object) -> list[tuple]:
    return [
        (
        segment.start_index,
        segment.end_index,
        segment.stable_id,
        segment.value,
        segment.weight_sum,
        tuple(
            (source.source_id, source.weight_sum, source.sample_count)
            for source in segment.weight_sources
        ),
        )
        for segment in fit.segments
    ]


def core_segment_signature(fit: object) -> list[tuple]:
    return [
        (
            segment.start_index,
            segment.end_index,
            segment.stable_id,
            segment.value,
            segment.weight_sum,
        )
        for segment in fit.segments
    ]


def violation_signature(fit: object) -> list[tuple]:
    return [
        (
            violation.position,
            violation.left_start,
            violation.left_end,
            violation.right_start,
            violation.right_end,
            violation.left_value,
            violation.right_value,
            violation.detected_at_index,
            violation.merge_order,
        )
        for violation in fit.violations
    ]


class BasicPavaTests(unittest.TestCase):
    def test_known_fold_weights_and_violations(self) -> None:
        x = [0, 1, 2, 3, 4]
        y = [0.9, 0.1, 0.2, 0.8, 0.7]
        w = [1.0, 2.0, 1.0, 3.0, 100.0]
        fit = fit_monotonic(x, y, w, weight_sources=["a", "a", "a", "b", "tail"])

        expected = [0.325, 0.325, 0.325, 72.4 / 103, 72.4 / 103]
        self.assertEqual(len(fit.fitted_values), 5)
        for actual, wanted in zip(fit.fitted_values, expected):
            self.assertLess(abs(actual - wanted), 1e-12)

        self.assertEqual(
            [(segment.start_index, segment.end_index) for segment in fit.segments],
            [(0, 2), (3, 4)],
        )
        self.assertEqual(
            [(v.position, v.left_start, v.right_end) for v in fit.violations],
            [(1, 0, 1), (2, 0, 2), (4, 3, 4)],
        )
        self.assertTrue(fit.monotonicity["is_monotonic"])
        self.assertEqual(fit.stats["n_violations"], 3)

        tail_segment = fit.segments[1]
        source_ids = {source.source_id for source in tail_segment.weight_sources}
        self.assertEqual(source_ids, {"b", "tail"})
        tail_source = next(
            source
            for source in tail_segment.weight_sources
            if source.source_id == "tail"
        )
        self.assertEqual(tail_source.weight_sum, 100.0)
        self.assertEqual(tail_source.sample_count, 1)
        self.assertGreater(tail_segment.value, 0.019)

    def test_monotone_input_has_one_sample_segments_without_folds(self) -> None:
        fit = fit_monotonic([0, 1, 2], [0.1, 0.4, 0.9], [1, 1, 1])
        self.assertEqual(fit.fitted_values, [0.1, 0.4, 0.9])
        self.assertEqual(len(fit.segments), 3)
        self.assertEqual(fit.violations, [])
        self.assertTrue(fit.monotonicity["is_monotonic"])

    def test_tied_targets_coalesce_into_one_plateau(self) -> None:
        fit = fit_monotonic(
            [0.0, 0.2, 0.5, 0.9],
            [0.5, 0.5, 0.5, 0.5],
            [1.0, 2.0, 3.0, 4.0],
        )
        self.assertEqual(len(fit.segments), 1)
        self.assertEqual(fit.segments[0].start_index, 0)
        self.assertEqual(fit.segments[0].end_index, 3)
        self.assertAlmostEqual(fit.segments[0].value, 0.5, places=15)
        self.assertEqual(fit.fitted_values, [0.5] * 4)
        self.assertEqual(fit.violations, [])

    def test_empty_input_and_empty_shards(self) -> None:
        fit = fit_monotonic([], [])
        self.assertEqual(fit.fitted_values, [])
        self.assertEqual(fit.segments, [])
        self.assertEqual(fit.predictions, [])
        self.assertTrue(fit.monotonicity["is_monotonic"])
        json.loads(fit.to_json())

        session = MonotonicCalibrationSession()
        empty_report = session.add_batch([], [])
        self.assertTrue(empty_report["empty"])
        self.assertEqual(session.engine.block_count_live, 0)
        session.add_batch([0, 1], [0.2, 0.8])
        another_empty = session.add_batch([], [])
        self.assertTrue(another_empty["empty"])
        result = session.finish()
        self.assertEqual(result.fitted_values, [0.2, 0.8])
        self.assertEqual(result.stats["empty_batches"], 2)

    def test_duplicate_features_are_deterministic_and_chunk_stable(self) -> None:
        x = [0.1, 0.1, 0.1, 0.2, 0.2, 0.3]
        y = [0.9, 0.1, 0.4, 0.2, 0.8, 0.7]
        full = fit_monotonic(x, y)
        chunked = run_chunked(
            x, y, None, [2, 0, 3, 1], recover_after=1
        )
        self.assertEqual(chunked.fitted_values, full.fitted_values)
        self.assertEqual(
            core_segment_signature(chunked), core_segment_signature(full)
        )
        self.assertEqual(violation_signature(chunked), violation_signature(full))
        self.assertTrue(chunked.monotonicity["is_monotonic"])
        source_ids = {
            source.source_id
            for segment in chunked.segments
            for source in segment.weight_sources
        }
        self.assertEqual(source_ids, {"shard-0", "shard-2", "shard-3"})

    def test_extreme_weights_and_high_weight_tail_are_retained(self) -> None:
        x = [0.0, 0.25, 0.5, 0.75, 1.0]
        y = [0.0, 1.0, 1.0, 0.0, 0.25]
        w = [1e-300, 1e-12, 1.0, 1.0, 1e12]
        fit = fit_monotonic(x, y, w)
        self.assertTrue(fit.monotonicity["is_monotonic"])
        self.assertEqual(fit.n_samples, 5)

        total_weight = sum(segment.weight_sum for segment in fit.segments)
        self.assertGreater(total_weight, 1e11)
        tail_indices = [
            index
            for segment in fit.segments
            for index in range(segment.start_index, segment.end_index + 1)
        ]
        self.assertIn(4, tail_indices)

        # The 1e12 tail must dominate the final pooled plateau rather than be
        # discarded or treated as an old weight from another segment.
        last_segment = fit.segments[-1]
        self.assertGreater(last_segment.weight_sum, 1e11)
        self.assertAlmostEqual(last_segment.value, 0.25, delta=1e-10)

        recovered = run_chunked(
            x, y, w, [2, 2, 1], recover_after=0
        )
        self.assertEqual(recovered.fitted_values, fit.fitted_values)
        self.assertEqual(
            core_segment_signature(recovered), core_segment_signature(fit)
        )
        recovered_sources = {
            source.source_id: source.weight_sum
            for segment in recovered.segments
            for source in segment.weight_sources
        }
        self.assertIn("shard-2", recovered_sources)
        self.assertGreater(recovered_sources["shard-2"], 1e11)

    def test_invalid_stream_order_and_weights(self) -> None:
        session = MonotonicCalibrationSession()
        session.add_batch([0, 1], [0, 1])
        with self.assertRaises(ValueError):
            session.add_batch([0.9, 2], [0, 1])
        with self.assertRaises(ValueError):
            fit_monotonic([0, 1], [0, 1], [-1.0, 1.0])
        with self.assertRaises(ValueError):
            fit_monotonic([0, math.nan], [0, 1])
        with self.assertRaises(ValueError):
            fit_monotonic([0, 1], [0])


class WeightIdentityTests(unittest.TestCase):
    def test_weights_partition_segments_without_reuse(self) -> None:
        x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        y = [0.95, 0.2, 0.3, 0.1, 0.8, 0.7, 0.9, 0.25]
        w = [1.0, 2.0, 0.5, 3.0, 4.0, 1.5, 2.5, 100.0]
        sources = ["a", "a", "b", "b", "c", "c", "tail", "tail"]
        fit = fit_monotonic(x, y, w, weight_sources=sources)

        ranges = [
            (segment.start_index, segment.end_index) for segment in fit.segments
        ]
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(x) - 1)
        for previous, current in zip(ranges, ranges[1:]):
            self.assertEqual(previous[1] + 1, current[0])

        reported_total = 0.0
        source_totals: dict[object, float] = {}
        for segment in fit.segments:
            local_weight_total = sum(
                w[index]
                for index in range(segment.start_index, segment.end_index + 1)
            )
            self.assertAlmostEqual(
                segment.weight_sum, local_weight_total, delta=1e-12
            )
            reported_total += segment.weight_sum
            for source in segment.weight_sources:
                source_totals[source.source_id] = (
                    source_totals.get(source.source_id, 0.0)
                    + source.weight_sum
                )

        self.assertAlmostEqual(reported_total, sum(w), delta=1e-10)
        expected_source_totals = {
            source: sum(
                weight for weight, label in zip(w, sources) if label == source
            )
            for source in set(sources)
        }
        for source_id, expected in expected_source_totals.items():
            self.assertAlmostEqual(source_totals[source_id], expected, delta=1e-10)

        last = fit.segments[-1]
        self.assertIn(7, range(last.start_index, last.end_index + 1))
        tail_contributions = [
            source.weight_sum
            for segment in fit.segments
            for source in segment.weight_sources
            if source.source_id == "tail"
        ]
        self.assertAlmostEqual(sum(tail_contributions), 102.5, delta=1e-12)


class RecoveryAndRandomContractTests(unittest.TestCase):
    def test_random_chunking_checkpoint_recovery_matches_full_batch(self) -> None:
        rng = random.Random(20261212)
        feature_values = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

        for case in range(40):
            n = rng.randint(1, 180)
            x = sorted(rng.choice(feature_values) for _ in range(n))
            y = [rng.random() for _ in range(n)]
            use_weights = case % 3 != 0
            w = (
                [rng.choice([0.1, 0.25, 0.5, 1.0, 2.0, 7.0, 1e-3, 1e3]) for _ in range(n)]
                if use_weights
                else None
            )

            cuts = sorted({0, n, rng.randrange(n + 1), rng.randrange(n + 1)})
            sizes = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)]
            recover_after = rng.randrange(len(sizes))

            full = fit_monotonic(x, y, w, merge_equal=True)
            with tempfile.TemporaryDirectory() as directory:
                checkpoint_path = Path(directory) / "checkpoint.json"
                recovered = run_chunked(
                    x,
                    y,
                    w,
                    sizes,
                    recover_after=recover_after,
                    checkpoint_file=checkpoint_path,
                )

            self.assertEqual(recovered.n_samples, n)
            self.assertEqual(recovered.fitted_values, full.fitted_values, case)
            self.assertEqual(
                core_segment_signature(recovered), core_segment_signature(full), case
            )
            self.assertEqual(
                violation_signature(recovered), violation_signature(full), case
            )
            self.assertGreaterEqual(recovered.interruption["recovery_count"], 1)
            self.assertTrue(recovered.monotonicity["is_monotonic"])

            plain = MonotonicCalibrationSession(job_id="plain-chunks")
            offset = 0
            for chunk_index, size in enumerate(sizes):
                end = min(n, offset + size)
                if size:
                    plain.add_batch(
                        x[offset:end],
                        y[offset:end],
                        None if w is None else w[offset:end],
                        source_id=f"shard-{chunk_index}",
                        batch_id=f"batch-{chunk_index:03d}",
                    )
                offset = end
            plain_fit = plain.finish()
            self.assertEqual(
                segment_signature(recovered), segment_signature(plain_fit), case
            )

            reference_fitted, reference_boundaries = exact_pava(
                x, y, w, merge_equal=True
            )
            max_error = max(
                abs(a - b)
                for a, b in zip(full.fitted_values, reference_fitted)
            )
            self.assertLess(max_error, 1e-8, (case, max_error))

    def test_multiple_checkpoint_generations_keep_identity(self) -> None:
        x = list(range(30))
        y = [((i * 37) % 11) / 11 for i in range(30)]
        w = [1.0 + (i % 5) for i in range(30)]
        full = fit_monotonic(x, y, w)

        first = MonotonicCalibrationSession(job_id="multi-cp")
        first.add_batch(x[:10], y[:10], w[:10], source_id="a")
        cp1 = first.suspend("first")
        second = MonotonicCalibrationSession.from_checkpoint(cp1)
        second.add_batch(x[10:20], y[10:20], w[10:20], source_id="b")
        cp2 = second.suspend("second")
        third = MonotonicCalibrationSession.from_checkpoint(cp2)
        third.add_batch(x[20:], y[20:], w[20:], source_id="c")
        recovered = third.finish()

        self.assertEqual(recovered.fitted_values, full.fitted_values)
        self.assertEqual(
            core_segment_signature(recovered), core_segment_signature(full)
        )
        self.assertEqual(recovered.interruption["recovery_count"], 2)
        self.assertEqual(len(recovered.interruption["checkpoint_ids"]), 2)

    def test_checkpoint_json_is_portable_and_contains_status(self) -> None:
        session = MonotonicCalibrationSession(job_id="json-cp")
        session.add_batch([0, 1], [1, 0], [1, 1], source_id="shard")
        checkpoint = session.suspend("crash")
        encoded = json.dumps(checkpoint)
        restored = MonotonicCalibrationSession.from_checkpoint(json.loads(encoded))
        self.assertEqual(restored.status, "recovered")
        self.assertEqual(restored.interruption["state"], "interrupted")
        result = restored.finish()
        self.assertEqual(result.interruption["state"], "recovered")
        self.assertEqual(result.interruption["last_reason"], "crash")


class PredictionAndCliTests(unittest.TestCase):
    def test_predictions_are_step_function(self) -> None:
        fit = fit_monotonic([0, 1, 2], [0.0, 0.0, 1.0])
        self.assertEqual(fit.predict(0.5), 0.0)
        self.assertEqual(fit.predict([-1.0, 1.5, 3.0]), [0.0, 0.0, 1.0])
        self.assertEqual(
            fit.predict([0.0, 2.0], boundary="right", out_of_bounds="clip"),
            [0.0, 1.0],
        )
        with self.assertRaises(ValueError):
            fit.predict(5.0, out_of_bounds="raise")

    def test_cli_fit_json_roundtrip(self) -> None:
        payload = {
            "features": [0, 1, 2, 3, 4],
            "targets": [0.9, 0.1, 0.2, 0.8, 0.7],
            "weights": [1, 2, 1, 3, 100],
            "queries": [0.2, 2.8, 4.0],
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "monotonic_calibration",
                    "fit",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["schema"], "monotonic-calibration/v1")
            self.assertEqual(len(result["fitted_values"]), 5)
            self.assertEqual(len(result["predictions"]), 3)
            self.assertTrue(result["monotonicity"]["is_monotonic"])
            self.assertEqual(len(result["violations"]), 3)


class EngineStateTests(unittest.TestCase):
    def test_state_size_tracks_live_knots(self) -> None:
        sorted_targets = [i / 100 for i in range(100)]
        engine = PavaEngine()
        engine.add_batch(list(range(100)), sorted_targets)
        self.assertEqual(engine.block_count_live, 100)

        folded = [0.9] * 50 + [0.1] * 50
        engine2 = PavaEngine()
        engine2.add_batch(list(range(100)), folded)
        self.assertEqual(engine2.block_count_live, 1)
        self.assertEqual(engine2.processed, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
