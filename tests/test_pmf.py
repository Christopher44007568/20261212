import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pmf_training import FastPMFTrainer, HighPrecisionPMFReference, PMFTrainer, PMFConfig
from pmf_training.cli import main as cli_main
from pmf_training.errors import CheckpointFormatError, DuplicateRatingError

ROOT = Path(__file__).resolve().parents[1]
BUILD_TMP = ROOT / ".build-tmp"
BUILD_TMP.mkdir(exist_ok=True)


def small_records():
    return [
        ("u1", "i1", 4.0),
        ("u1", "i2", 2.5),
        ("u2", "i1", 5.0),
        ("u1", "i1", 4.0),
        ("u2", "i3", 1.0),
        ("u3", "i2", 3.5),
        ("u3", "i2", 3.5),
        ("", "i9", 3.0),
        ("u9", "", 2.0),
    ]


class PMFCoreTests(unittest.TestCase):
    def test_empty_state_and_unknown_prediction_do_not_allocate(self):
        trainer = PMFTrainer(PMFConfig(rank=3, emit_regularization=False))
        snapshot = trainer.snapshot()
        self.assertEqual(snapshot.users, ())
        self.assertEqual(snapshot.items, ())
        self.assertEqual(snapshot.objective.total_objective, 0.0)
        self.assertEqual(trainer.predict("missing-user", "missing-item"), 0.0)
        self.assertEqual(trainer.counts["users"], 0)
        self.assertEqual(trainer.counts["items"], 0)
        trainer.close()

    def test_native_trajectory_matches_high_precision_reference(self):
        config = PMFConfig(
            rank=4,
            learning_rate=0.035,
            factor_regularization=0.012,
            bias_regularization=0.018,
            init_scale=0.11,
            seed=918273,
            emit_regularization=False,
        )
        trainer = PMFTrainer(config)
        reference = HighPrecisionPMFReference(config)
        max_factor_diff = 0.0
        max_score_diff = 0.0
        for record in small_records():
            actual = trainer.apply_rating(record, include_factors=True)
            expected = reference.apply(record)
            if actual.accepted:
                self.assertTrue(expected["accepted"])
                self.assertEqual(actual.user_version, expected["user_version"])
                self.assertEqual(actual.item_version, expected["item_version"])
                max_factor_diff = max(
                    max_factor_diff,
                    max(abs(a - b) for a, b in zip(actual.user_factor, expected["user_factor"])),
                    max(abs(a - b) for a, b in zip(actual.item_factor, expected["item_factor"])),
                )
                max_score_diff = max(
                    max_score_diff,
                    abs(actual.score_after - expected["score_after"]),
                )
        self.assertLess(max_factor_diff, 1e-12)
        self.assertLess(max_score_diff, 1e-12)
        self.assertEqual(trainer.counts["applied"], 5)
        self.assertEqual(trainer.counts["duplicates"], 2)
        self.assertEqual(trainer.counts["invalid"], 2)
        trainer.close()

    def test_duplicate_pair_is_idempotent_across_replay(self):
        config = PMFConfig(rank=2, emit_regularization=False)
        trainer = PMFTrainer(config)
        first = trainer.apply_rating(("u", "i", 4.0))
        second = trainer.apply_rating(("u", "i", 4.0))
        self.assertTrue(first.accepted)
        self.assertFalse(second.accepted)
        self.assertTrue(second.duplicate)
        self.assertEqual(trainer.version, 1)
        self.assertEqual(trainer.counts["unique_pairs"], 1)
        with tempfile.TemporaryDirectory(dir=BUILD_TMP) as directory:
            checkpoint = Path(directory) / "cp.json"
            trainer.save_checkpoint(checkpoint)
            restored = PMFTrainer.load_checkpoint(checkpoint)
            replay = restored.apply_rating(("u", "i", 4.0))
            self.assertTrue(replay.duplicate)
            self.assertEqual(restored.version, 1)
            self.assertEqual(restored.snapshot().users[0].version, 1)
            restored.close()
        trainer.close()

    def test_conflicting_duplicate_policy_can_fail_fast(self):
        config = PMFConfig(rank=2, conflict_policy="error", emit_regularization=False)
        trainer = PMFTrainer(config)
        trainer.apply_rating(("u", "i", 4.0))
        with self.assertRaises(DuplicateRatingError):
            trainer.apply_rating(("u", "i", 4.5))
        self.assertEqual(trainer.version, 1)
        trainer.close()

    def test_checkpoint_recovery_matches_continuous_trajectory(self):
        config = PMFConfig(rank=5, learning_rate=0.025, seed=4242, emit_regularization=False)
        records = [
            (f"u{i % 17}", f"i{(i * 5) % 11}", 1.0 + (i % 5) + 0.1 * (i % 3))
            for i in range(180)
        ]
        records.extend([records[4], records[9], ("u-sparse", "i-sparse", 4.2)])
        continuous = PMFTrainer(config)
        recovered = PMFTrainer(config)
        with tempfile.TemporaryDirectory(dir=BUILD_TMP) as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            for record in records[:80]:
                continuous.apply_rating(record)
                recovered.apply_rating(record)
            recovered.save_checkpoint(checkpoint)
            restored = PMFTrainer.load_checkpoint(checkpoint)
            for record in records[80:]:
                continuous.apply_rating(record)
                restored.apply_rating(record)
            expected = continuous.snapshot()
            actual = restored.snapshot()
            self.assertEqual(actual.model_version, expected.model_version)
            self.assertEqual(len(actual.users), len(expected.users))
            self.assertEqual(len(actual.items), len(expected.items))
            for actual_user, expected_user in zip(actual.users, expected.users):
                self.assertEqual(actual_user.entity_id, expected_user.entity_id)
                self.assertEqual(actual_user.version, expected_user.version)
                self.assertTrue(all(abs(a - b) < 1e-12 for a, b in zip(actual_user.factor, expected_user.factor)))
            for actual_item, expected_item in zip(actual.items, expected.items):
                self.assertEqual(actual_item.entity_id, expected_item.entity_id)
                self.assertTrue(all(abs(a - b) < 1e-12 for a, b in zip(actual_item.factor, expected_item.factor)))
            replay_report = restored.apply_records(records[:80], shard_id="replay")
            self.assertEqual(replay_report.accepted, 0)
            self.assertEqual(replay_report.duplicates, 80)
            restored.close()
        continuous.close()
        recovered.close()

    def test_duplicate_checkpoint_identities_are_rejected(self):
        trainer = PMFTrainer(PMFConfig(rank=2, emit_regularization=False))
        trainer.apply_rating(("u1", "i1", 3.0))
        with tempfile.TemporaryDirectory(dir=BUILD_TMP) as directory:
            path = Path(directory) / "cp.json"
            trainer.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["users"].append(dict(payload["users"][0]))
            bad_path = Path(directory) / "bad.json"
            bad_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(CheckpointFormatError):
                PMFTrainer.load_checkpoint(bad_path)
        trainer.close()

    def test_sparse_identities_grow_state_only_for_active_entities(self):
        trainer = PMFTrainer(PMFConfig(rank=8, use_native=True, emit_regularization=False))
        trainer.apply_rating(("u_9000000001", "i_8000000001", 3.25))
        trainer.apply_rating(("u_9000000002", "i_8000000002", 2.75))
        self.assertEqual(trainer.counts["users"], 2)
        self.assertEqual(trainer.counts["items"], 2)
        self.assertEqual(trainer._kernel.user_count, 2)
        self.assertEqual(trainer._kernel.item_count, 2)
        self.assertEqual(trainer.predict("u_never_seen", "i_never_seen"), trainer.global_mean)
        self.assertEqual(trainer.counts["users"], 2)
        self.assertEqual(trainer.counts["items"], 2)
        trainer.close()

    def test_python_and_native_kernels_agree(self):
        config = PMFConfig(rank=4, learning_rate=0.04, seed=55, emit_regularization=False)
        native = PMFTrainer(config)
        python = PMFTrainer(
            PMFConfig(
                rank=config.rank,
                learning_rate=config.learning_rate,
                factor_regularization=config.factor_regularization,
                bias_regularization=config.bias_regularization,
                init_scale=config.init_scale,
                seed=config.seed,
                global_mean=config.global_mean,
                emit_regularization=False,
                use_native=False,
            )
        )
        for record in small_records():
            native.apply_rating(record)
            python.apply_rating(record)
        native_snapshot = native.snapshot()
        python_snapshot = python.snapshot()
        max_diff = max(
            max(abs(a - b) for a, b in zip(nu.factor, pu.factor))
            for nu, pu in zip(native_snapshot.users, python_snapshot.users)
        )
        self.assertLess(max_diff, 1e-12)
        native.close()
        python.close()

    def test_fast_batch_deduplicates_and_reports_versions(self):
        trainer = FastPMFTrainer(PMFConfig(rank=3, seed=9))
        users = ["u1", "u1", "u2", "u2"]
        items = ["i1", "i1", "i2", "i1"]
        ratings = [4.0, 4.0, 3.0, 5.0]
        report = trainer.ingest(users, items, ratings)
        self.assertEqual((report.received, report.accepted, report.duplicates), (4, 3, 1))
        self.assertEqual((report.user_count, report.item_count, report.unique_pairs), (2, 2, 3))
        repeat = trainer.ingest(users, items, ratings)
        self.assertEqual((repeat.accepted, repeat.duplicates), (0, 4))
        self.assertEqual(trainer.kernel.entity_state("user", 0)[2], 1)
        self.assertEqual(trainer.kernel.entity_state("user", 1)[2], 2)
        trainer.close()

    def test_fast_batch_matches_high_precision_trajectory(self):
        import random

        config = PMFConfig(rank=4, learning_rate=0.025, seed=8675309)
        rng = random.Random(8675309)
        records = [
            (f"u{rng.randrange(80):04d}", f"i{rng.randrange(70):04d}", round(rng.uniform(0.5, 5.0), 6))
            for _ in range(900)
        ]
        records.extend([records[0], records[7], ("u_fast_sparse", "i_fast_sparse", 4.1)])
        fast = FastPMFTrainer(config)
        report = fast.ingest(
            [record[0] for record in records],
            [record[1] for record in records],
            [record[2] for record in records],
        )
        reference = HighPrecisionPMFReference(config)
        for record in records:
            reference.apply(record)
        expected = reference.snapshot()
        max_diff = 0.0
        for index in range(fast.kernel.user_count):
            entity_id = fast.kernel.entity_id("user", index)
            factors, bias, version, _ = fast.kernel.entity_state("user", index)
            expected_entity = expected["users"][entity_id]
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(factors, expected_entity["factor"])))
            max_diff = max(max_diff, abs(bias - expected_entity["bias"]))
            self.assertEqual(version, expected_entity["version"])
        for index in range(fast.kernel.item_count):
            entity_id = fast.kernel.entity_id("item", index)
            factors, bias, version, _ = fast.kernel.entity_state("item", index)
            expected_entity = expected["items"][entity_id]
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(factors, expected_entity["factor"])))
            max_diff = max(max_diff, abs(bias - expected_entity["bias"]))
            self.assertEqual(version, expected_entity["version"])
        self.assertLess(max_diff, 1e-10)
        self.assertEqual(report.unique_pairs, reference.sequence)
        fast.close()

    def test_cli_demo_writes_consistent_artifacts(self):
        with tempfile.TemporaryDirectory(dir=BUILD_TMP) as directory:
            output = Path(directory) / "run"
            code = cli_main(["--demo", "--output-dir", str(output), "--rank", "3", "--epochs", "1"])
            self.assertEqual(code, 0)
            summary = json.loads((output / "run-summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["ok"])
            self.assertTrue((output / "factors.json").exists())
            self.assertTrue((output / "trajectory.jsonl").exists())
            checkpoint = PMFTrainer.load_checkpoint(output / "checkpoint.json")
            self.assertEqual(checkpoint.verify_integrity()["ok"], True)
            checkpoint.close()


if __name__ == "__main__":
    unittest.main()
