"""Contract tests named after the UID 5-0063 acceptance surface."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concordance_audit import (  # noqa: E402
    IdentityConflictError,
    Record,
    ScoreDirection,
    audit_records,
    count_pair_tally,
    iter_comparable_pairs,
    normalize_identities,
    pair_identity_checksum,
)
from tests.reference import (  # noqa: E402
    all_censored_records,
    brute_force_tally,
    direction_reversed_records,
    mixed_ties_tail_records,
    same_time_event_censor_tied_records,
    simultaneous_events_records,
)


SIMULTANEOUS_INDEX_HP = (
    "0.33333333333333333333333333333333333333333333333333333333333333333333333333333333"
)
MIXED_INDEX_HP = (
    "0.66666666666666666666666666666666666666666666666666666666666666666666666666666667"
)


def run_cli(args: list[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "concordance_audit", *args],
        cwd=cwd,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
        encoding="utf-8",
    )


class CliAndIntervalTests(unittest.TestCase):
    def test_cli_json_and_pair_stream(self) -> None:
        records = mixed_ties_tail_records()
        payload = [
            {
                "id": record.identity,
                "time": record.time,
                "event": record.event,
                "score": record.score,
            }
            for record in records
        ]
        with tempfile.TemporaryDirectory(prefix="conc-cli-") as temporary:
            root = Path(temporary)
            input_path = root / "cohort.jsonl"
            pairs_path = root / "pairs.jsonl"
            output_path = root / "report.json"
            write_jsonl(input_path, payload)

            process = run_cli(
                [
                    str(input_path),
                    "--no-ci",
                    "--checksum",
                    "--emit-pairs",
                    str(pairs_path),
                    "--output",
                    str(output_path),
                    "--compact",
                ]
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["comparable_pairs"], 9)
            self.assertEqual(report["emitted_pair_count"], 9)
            self.assertEqual(report["effective_sample_count"], 6)
            self.assertAlmostEqual(report["index"], 2 / 3, places=15)
            self.assertIsInstance(report["pair_identity_checksum"], int)
            self.assertTrue(output_path.exists())

            pair_rows = [json.loads(line) for line in pairs_path.read_text().splitlines()]
            self.assertEqual(len(pair_rows), 9)
            required = {
                "event_id", "other_id", "event_time", "other_time",
                "event_score", "other_score", "time_relation", "score_relation",
                "score_direction",
            }
            for row in pair_rows:
                self.assertTrue(required.issubset(row))
                self.assertIn(row["score_relation"], {"concordant", "discordant", "tied_score"})

            streamed_ids = {
                tuple(sorted((row["event_id"], row["other_id"]))) for row in pair_rows
            }
            direct_ids = {
                tuple(sorted((pair.event_id, pair.other_id)))
                for pair in iter_comparable_pairs(records)
            }
            self.assertEqual(streamed_ids, direct_ids)

    def test_csv_aliases_and_deterministic_bootstrap_interval(self) -> None:
        csv_text = (
            "用户ID,结局时间,是否事件,风险评分\n"
            "a,1,事件,1\n"
            "b,2,1,2\n"
            "c,2,0,2\n"
            "d,3,0,3\n"
            "e,3,事件,0\n"
        )
        with tempfile.TemporaryDirectory(prefix="conc-csv-") as temporary:
            root = Path(temporary)
            csv_path = root / "cohort.csv"
            csv_path.write_text(csv_text, encoding="utf-8-sig")

            first = run_cli([str(csv_path), "--bootstrap-samples", "200", "--seed", "50063"])
            second = run_cli([str(csv_path), "--bootstrap-samples", "200", "--seed", "50063"])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(second.returncode, 0, second.stderr)
            first_report = json.loads(first.stdout)
            second_report = json.loads(second.stdout)

            self.assertEqual(first_report["interval_method"], "sample_bootstrap_percentile")
            self.assertEqual(first_report["confidence_interval"], second_report["confidence_interval"])
            self.assertEqual(first_report["interval_seed"], 50063)
            lower, upper = first_report["confidence_interval"]
            self.assertIsNotNone(lower)
            self.assertIsNotNone(upper)
            self.assertGreaterEqual(lower, 0.0)
            self.assertLessEqual(upper, 1.0)


class EdgeCaseContractTests(unittest.TestCase):
    def test_all_censored_is_not_concordant(self) -> None:
        report = audit_records(
            all_censored_records(),
            compute_interval=False,
            include_pair_checksum=True,
        )
        self.assertEqual(report["comparable_pairs"], 0)
        self.assertIsNone(report["index"])
        self.assertIsNone(report["index_high_precision"])
        self.assertEqual(report["concordant_pairs"], 0)
        self.assertEqual(report["discordant_pairs"], 0)
        self.assertEqual(report["participating_sample_count"], 0)
        self.assertTrue(report["pair_accounting_reconciled"])
        # The archived all-censored identity digest is the empty-pair seed.
        self.assertEqual(report["pair_identity_checksum"], 11400714819323198485)

        with tempfile.TemporaryDirectory(prefix="conc-all-censor-") as temporary:
            path = Path(temporary) / "all.json"
            path.write_text(json.dumps([
                {"id": "c1", "time": 1, "event": False, "score": 1},
                {"id": "c2", "time": 2, "event": False, "score": 2},
            ]), encoding="utf-8")
            process = run_cli([str(path), "--checksum"])
            self.assertEqual(process.returncode, 0, process.stderr)
            cli_report = json.loads(process.stdout)
            self.assertEqual(cli_report["comparable_pairs"], 0)
            self.assertIsNone(cli_report["index"])
            self.assertEqual(cli_report["confidence_interval"], [None, None])

    def test_empty_cohort(self) -> None:
        report = audit_records([], compute_interval=False, include_pair_checksum=True)
        self.assertEqual(report["effective_sample_count"], 0)
        self.assertEqual(report["total_pairs"], 0)
        self.assertEqual(report["comparable_pairs"], 0)
        self.assertIsNone(report["index"])
        self.assertTrue(report["pair_accounting_reconciled"])
        self.assertEqual(report["pair_identity_checksum"], 11400714819323198485)

    def test_simultaneous_events_are_not_ordered_pairs(self) -> None:
        records = simultaneous_events_records()
        tally = count_pair_tally(records)

        self.assertEqual(tally.comparable_pairs, 3)
        self.assertEqual(tally.participating_sample_count, 4)
        self.assertEqual(tally.simultaneous_event_event_pairs, 3)
        self.assertEqual(tally.tied_time_pairs, 0)
        self.assertEqual(tally.concordant_pairs, 1)
        self.assertEqual(tally.discordant_pairs, 2)
        self.assertAlmostEqual(tally.index(), 1 / 3, places=15)
        self.assertEqual(tally.index_high_precision(), SIMULTANEOUS_INDEX_HP)

        pair_ids = {
            tuple(sorted((pair.event_id, pair.other_id)))
            for pair in iter_comparable_pairs(records)
        }
        self.assertEqual(
            pair_ids,
            {("sim-0", "sim-1"), ("sim-0", "sim-2"), ("sim-0", "sim-3")},
        )

    def test_same_time_event_censor_and_tied_scores(self) -> None:
        records = same_time_event_censor_tied_records()
        tally = count_pair_tally(records)

        self.assertEqual(tally.comparable_pairs, 2)
        self.assertEqual(tally.tied_time_pairs, 2)
        self.assertEqual(tally.concordant_pairs, 1)
        self.assertEqual(tally.tied_score_pairs, 1)
        self.assertEqual(tally.discordant_pairs, 0)
        self.assertEqual(tally.index(), 0.75)
        self.assertEqual(tally.index_high_precision(), "0.75")
        self.assertEqual(tally.participating_sample_count, 3)

        pairs = list(iter_comparable_pairs(records))
        self.assertEqual({pair.score_relation.value for pair in pairs}, {"concordant", "tied_score"})
        self.assertTrue(all(pair.time_relation.value == "same_time_event_censored" for pair in pairs))

    def test_mixed_simultaneous_risk_groups_match_exact_counts(self) -> None:
        records = mixed_ties_tail_records()
        tally = count_pair_tally(records)

        self.assertEqual(tally.comparable_pairs, 9)
        self.assertEqual(tally.concordant_pairs, 4)
        self.assertEqual(tally.discordant_pairs, 1)
        self.assertEqual(tally.tied_score_pairs, 4)
        self.assertEqual(tally.tied_time_pairs, 2)
        self.assertEqual(tally.censored_earlier_pairs, 5)
        self.assertEqual(tally.simultaneous_event_event_pairs, 1)
        self.assertEqual(tally.simultaneous_censored_censored_pairs, 0)
        self.assertEqual(tally.participating_sample_count, 6)
        self.assertTrue(tally.reconciled)
        self.assertAlmostEqual(tally.index(), 2 / 3, places=15)
        self.assertEqual(tally.index_high_precision(), MIXED_INDEX_HP)

        brute = brute_force_tally(records)
        self.assertEqual(tally.to_dict(), brute.to_dict())

    def test_tail_single_event_does_not_create_phantom_pair(self) -> None:
        records = [
            Record("early-event", 1.0, True, 1.0),
            Record("mid-censor", 2.0, False, 2.0),
            Record("tail-event", 3.0, True, 3.0),
        ]
        tally = count_pair_tally(records)
        self.assertEqual(tally.comparable_pairs, 2)
        self.assertEqual(tally.censored_earlier_pairs, 1)
        self.assertTrue(tally.reconciled)

        pair_ids = {
            tuple(sorted((pair.event_id, pair.other_id)))
            for pair in iter_comparable_pairs(records)
        }
        self.assertEqual(pair_ids, {("early-event", "mid-censor"), ("early-event", "tail-event")})

    def test_direction_is_explicit_and_not_swapped(self) -> None:
        records = direction_reversed_records()
        risk = audit_records(records, score_direction=ScoreDirection.RISK, compute_interval=False)
        survival = audit_records(
            records,
            score_direction=ScoreDirection.SURVIVAL,
            compute_interval=False,
        )

        self.assertEqual(risk["direction"], "higher_score_predicts_earlier_event")
        self.assertEqual(risk["comparable_pairs"], 3)
        self.assertEqual(risk["index"], 0.0)
        self.assertEqual(survival["direction"], "higher_score_predicts_later_event")
        self.assertEqual(survival["index"], 1.0)
        self.assertEqual(survival["index_high_precision"], "1")
        self.assertEqual(survival["concordant_pairs"], 3)

        with tempfile.TemporaryDirectory(prefix="conc-direction-") as temporary:
            path = Path(temporary) / "dir.json"
            path.write_text(json.dumps([
                {"id": r.identity, "time": r.time, "event": r.event, "score": r.score}
                for r in records
            ]), encoding="utf-8")
            process = run_cli([str(path), "--direction", "survival", "--no-ci"])
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["score_direction"], "survival")
            self.assertEqual(report["index"], 1.0)


class RandomizedReferenceAndShardTests(unittest.TestCase):
    def test_fast_engine_matches_brute_force(self) -> None:
        rng = random.Random(500630063)
        for case_index in range(80):
            n = rng.randint(2, 140)
            time_pool = [1, 2, 3, 4, 5, 7, 10, 13]
            records = [
                Record(
                    f"r{case_index}-{i}",
                    float(rng.choice(time_pool)),
                    rng.random() > rng.choice([0.05, 0.25, 0.55, 0.85]),
                    rng.choice([0.0, 0.5, 1.0, 2.0]) if case_index % 3 == 0 else rng.gauss(0, 1),
                )
                for i in range(n)
            ]
            tolerance = 0.0 if case_index % 4 else 1e-9
            fast = count_pair_tally(records, score_tie_tolerance=tolerance)
            brute = brute_force_tally(records, tie_tolerance=tolerance)
            self.assertEqual(
                fast.to_dict(),
                brute.to_dict(),
                msg=f"case {case_index}: {fast.to_dict()} != {brute.to_dict()}",
            )
            fast_pairs = list(iter_comparable_pairs(records, score_tie_tolerance=tolerance))
            self.assertEqual(len(fast_pairs), fast.comparable_pairs)

    def test_exact_duplicate_identities_are_weighted_once(self) -> None:
        base = mixed_ties_tail_records()
        raw: list[Record] = []
        for record in base:
            raw.extend([record, record, record])
        random.Random(20261212).shuffle(raw)

        ledger = normalize_identities(raw)
        self.assertEqual(ledger.raw_record_count, 18)
        self.assertEqual(ledger.effective_sample_count, 6)
        self.assertEqual(ledger.exact_duplicate_record_count, 12)

        report = audit_records(raw, compute_interval=False, include_pair_checksum=True)
        base_report = audit_records(base, compute_interval=False, include_pair_checksum=True)
        self.assertEqual(report["effective_sample_count"], 6)
        self.assertEqual(report["comparable_pairs"], 9)
        self.assertEqual(report["pair_identity_checksum"], base_report["pair_identity_checksum"])
        self.assertEqual(report["index_high_precision"], base_report["index_high_precision"])

    def test_conflicting_identity_policy(self) -> None:
        records = [
            Record("shared", 1.0, True, 1.0),
            Record("shared", 2.0, False, 2.0),
            Record("other", 3.0, True, 3.0),
        ]
        with self.assertRaises(IdentityConflictError):
            normalize_identities(records, on_conflict="error")

        first = normalize_identities(records, on_conflict="first")
        self.assertEqual([record.identity for record in first.unique_records], ["shared", "other"])
        self.assertEqual(first.unique_records[0].time, 1.0)

        last = normalize_identities(records, on_conflict="last")
        self.assertEqual(last.unique_records[0].time, 2.0)
        self.assertFalse(last.unique_records[0].event)

        quarantine = normalize_identities(records, on_conflict="quarantine")
        self.assertEqual([record.identity for record in quarantine.unique_records], ["other"])
        self.assertEqual(quarantine.quarantined_identities, ["shared"])
        report = audit_records(records, on_conflict="quarantine", compute_interval=False)
        self.assertEqual(report["effective_sample_count"], 1)
        self.assertEqual(report["comparable_pairs"], 0)
        self.assertEqual(report["quarantined_identity_count"], 1)

    def test_shard_reorder_and_accumulator_are_invariant(self) -> None:
        rng = random.Random(20261212)
        records = [
            Record(
                f"shard-id-{i:04d}",
                float(rng.randint(1, 24)),
                rng.random() > 0.32,
                rng.choice([0.0, 0.5, 1.0, 1.5]) if rng.random() < 0.18 else rng.gauss(0, 1),
            )
            for i in range(180)
        ]
        rows = [
            {"id": r.identity, "time": r.time, "event": r.event, "score": r.score}
            for r in records
        ]
        shards = [rows[i::4] for i in range(4)]

        with tempfile.TemporaryDirectory(prefix="conc-shards-") as temporary:
            root = Path(temporary)
            paths = []
            for index, shard in enumerate(shards):
                path = root / f"shard-{index}.jsonl"
                shuffled = shard[:]
                rng.shuffle(shuffled)
                write_jsonl(path, shuffled)
                paths.append(path)

            order_a = [str(path) for path in paths]
            order_b = [str(path) for path in reversed(paths)]
            first = run_cli([*order_a, "--no-ci", "--checksum", "--compact"])
            second = run_cli([*order_b, "--no-ci", "--checksum", "--compact"])
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(second.returncode, 0, second.stderr)
            first_report = json.loads(first.stdout)
            second_report = json.loads(second.stdout)

            for key in (
                "input_record_count", "effective_sample_count", "comparable_pairs",
                "concordant_pairs", "discordant_pairs", "tied_score_pairs",
                "tied_time_pairs", "index", "index_high_precision",
                "pair_identity_checksum", "pair_accounting_reconciled",
            ):
                self.assertEqual(first_report[key], second_report[key], msg=key)

            direct = audit_records(records, compute_interval=False, include_pair_checksum=True)
            self.assertEqual(first_report["comparable_pairs"], direct["comparable_pairs"])
            self.assertEqual(first_report["pair_identity_checksum"], direct["pair_identity_checksum"])


if __name__ == "__main__":
    unittest.main()
