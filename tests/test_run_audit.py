from __future__ import annotations

import json
import subprocess
import sys
import unittest
from itertools import groupby
from pathlib import Path

from run_audit import (
    AuditResult,
    InvalidBitError,
    RunAuditor,
    RunAuditError,
    RunIdentity,
    audit_chunked,
    audit_sequence,
    audit_split,
    reference_audit,
)

ROOT = Path(__file__).resolve().parents[1]

SEGMENT_FIELDS = (
    "valid_bit_count",
    "run_count",
    "zero_count",
    "one_count",
    "first_run",
    "last_run",
    "longest_run",
    "longest_run_tie_count",
    "anomaly_positions",
    "randomness",
    "audit_verdict",
)


def assert_same_segmentation(testcase: unittest.TestCase, actual: AuditResult, expected: AuditResult) -> None:
    for field_name in SEGMENT_FIELDS:
        testcase.assertEqual(
            getattr(actual, field_name),
            getattr(expected, field_name),
            msg=f"segment field {field_name} differs",
        )


class RequiredBoundaryCasesTest(unittest.TestCase):
    def test_empty_sequence_is_not_all_zero(self) -> None:
        for sequence in ("", b"", bytearray(), [], iter(())):
            with self.subTest(sequence=sequence):
                result = audit_sequence(sequence)
                self.assertEqual(result.valid_bit_count, 0)
                self.assertEqual(result.run_count, 0)
                self.assertIsNone(result.first_run)
                self.assertIsNone(result.last_run)
                self.assertIsNone(result.longest_run)
                self.assertEqual(result.anomaly_positions, ())
                self.assertEqual(result.audit_verdict, "empty")
                self.assertEqual(result.randomness.verdict, "indeterminate")

    def test_all_zero_all_one_and_single_points(self) -> None:
        for scalar, bit in ((0, 0), (1, 1)):
            with self.subTest(scalar=scalar):
                result = audit_sequence(scalar)
                self.assertEqual(result.valid_bit_count, 1)
                self.assertEqual(result.run_count, 1)
                self.assertEqual(result.longest_run, RunIdentity(1, bit, 0, 0, 1))

        cases = {
            "0": RunIdentity(1, 0, 0, 0, 1),
            "1": RunIdentity(1, 1, 0, 0, 1),
            "0000": RunIdentity(1, 0, 0, 3, 4),
            "11111": RunIdentity(1, 1, 0, 4, 5),
            "0" * 32: RunIdentity(1, 0, 0, 31, 32),
            "1" * 32: RunIdentity(1, 1, 0, 31, 32),
        }
        for sequence, expected_run in cases.items():
            with self.subTest(sequence=sequence):
                result = audit_sequence(sequence)
                self.assertEqual(result.valid_bit_count, len(sequence))
                self.assertEqual(result.run_count, 1)
                self.assertEqual(result.first_run, expected_run)
                self.assertEqual(result.last_run, expected_run)
                self.assertEqual(result.longest_run, expected_run)
                self.assertEqual(result.longest_run_tie_count, 1)
                self.assertEqual(result.zero_count + result.one_count, len(sequence))

    def test_alternating_sequence_uses_earliest_tie_as_longest(self) -> None:
        result = audit_sequence("010101")
        self.assertEqual(result.run_count, 6)
        self.assertEqual(result.first_run, RunIdentity(1, 0, 0, 0, 1))
        self.assertEqual(result.last_run, RunIdentity(6, 1, 5, 5, 1))
        self.assertEqual(result.longest_run, RunIdentity(1, 0, 0, 0, 1))
        self.assertEqual(result.longest_run_tie_count, 6)

    def test_boundary_crossing_long_run_keeps_global_identity(self) -> None:
        sequence = "01" + "0" * 64 + "10"
        expected_longest = RunIdentity(index=3, bit=0, start=2, end=65, length=64)

        whole = reference_audit(sequence)
        self.assertEqual(whole.run_count, 5)
        self.assertEqual(whole.first_run, RunIdentity(1, 0, 0, 0, 1))
        self.assertEqual(whole.last_run, RunIdentity(5, 0, 67, 67, 1))
        self.assertEqual(whole.longest_run, expected_longest)
        self.assertEqual(len(whole.anomaly_positions), 1)
        self.assertEqual(whole.anomaly_positions[0].run, expected_longest)

        for chunk_size in range(1, len(sequence) + 2):
            with self.subTest(chunk_size=chunk_size):
                split = audit_split(sequence, chunk_size)
                assert_same_segmentation(self, split, whole)
                status = split.chunk_status
                self.assertEqual(status.state_resets, 0)
                self.assertEqual(status.processed_bits, len(sequence))
                self.assertEqual(status.boundary_checks, status.chunk_calls - 1)
                self.assertEqual(
                    status.boundary_same_bit + status.boundary_changed_bit,
                    status.boundary_checks,
                )

        fixed = audit_split(sequence, 7)
        self.assertEqual(fixed.chunk_status.chunk_calls, 10)
        self.assertEqual(fixed.chunk_status.last_chunk_size, 5)
        self.assertEqual(fixed.chunk_status.boundary_checks, 9)
        self.assertEqual(fixed.chunk_status.boundary_same_bit, 9)
        self.assertEqual(fixed.chunk_status.boundary_changed_bit, 0)

        batches = [sequence[i : i + 7] for i in range(0, len(sequence), 7)]
        streamed = audit_chunked(batches)
        assert_same_segmentation(self, streamed, whole)

        # A naive per-chunk reset would see at most seven repeated events here.
        local_max = max(
            max(len(list(group)) for _, group in groupby(batch))
            for batch in batches
        )
        self.assertEqual(local_max, 7)
        self.assertEqual(fixed.longest_run.length, 64)


class ChunkingEquivalenceTest(unittest.TestCase):
    def test_every_short_binary_string_and_chunk_size(self) -> None:
        for length in range(11):
            for value in range(1 << length):
                sequence = "".join(str((value >> index) & 1) for index in range(length))
                expected = reference_audit(sequence)
                chunk_sizes = {1, 2, 3, max(1, length // 2), length + 1}
                if length > 0:
                    chunk_sizes.add(length)
                for chunk_size in chunk_sizes:
                    with self.subTest(sequence=sequence, chunk_size=chunk_size):
                        actual = audit_split(sequence, chunk_size)
                        assert_same_segmentation(self, actual, expected)

    def test_deterministic_random_and_repetitive_sequences(self) -> None:
        import random

        rng = random.Random(20261212)
        sequences = [
            "".join(rng.choice("01") for _ in range(length))
            for length in range(1, 180, 7)
        ]
        sequences.extend(
            "0" * long_length
            + "1" * long_length
            + "01" * 20
            + "1" * long_length
            for long_length in (3, 8, 17, 40)
        )
        sequences.append("010" * 100)

        for sequence in sequences:
            expected = reference_audit(sequence)
            for chunk_size in (1, 2, 3, 5, 13, 64, 1000):
                actual = audit_split(sequence, chunk_size)
                assert_same_segmentation(self, actual, expected)

            cut_points = sorted({0, len(sequence), *rng.sample(range(1, len(sequence)), min(20, len(sequence) - 1))})
            batches = [sequence[start:end] for start, end in zip(cut_points, cut_points[1:])]
            actual = audit_chunked(batches)
            assert_same_segmentation(self, actual, expected)

    def test_input_representations_share_identity(self) -> None:
        sequence = "01" + "0" * 23 + "101" + "1" * 19
        expected = reference_audit(sequence, long_run_alpha=None)
        numeric_bytes = bytes(int(bit) for bit in sequence)
        integer_list = [int(bit) for bit in sequence]

        representations = [
            sequence,
            sequence.encode("ascii"),
            bytearray(sequence.encode("ascii")),
            memoryview(sequence.encode("ascii")),
            numeric_bytes,
            bytearray(numeric_bytes),
            integer_list,
            tuple(integer_list),
            iter(integer_list),
        ]
        for representation in representations:
            with self.subTest(type=type(representation).__name__):
                actual = audit_sequence(representation, long_run_alpha=None)
                assert_same_segmentation(self, actual, expected)

    def test_empty_batches_do_not_change_logical_sequence(self) -> None:
        expected = reference_audit("0100")
        actual = audit_chunked(["", "01", "", "00", ""])
        assert_same_segmentation(self, actual, expected)
        self.assertEqual(actual.chunk_status.chunk_calls, 5)
        self.assertEqual(actual.chunk_status.empty_chunk_calls, 3)
        self.assertEqual(actual.chunk_status.nonempty_chunk_calls, 2)

    def test_repeated_batches_are_concatenated_not_deduplicated(self) -> None:
        base = "0100011101"
        for repetitions in (1, 2, 5):
            repeated = base * repetitions
            expected = reference_audit(repeated)
            streamed = audit_chunked([base] * repetitions)
            split = audit_split(repeated, 3)
            assert_same_segmentation(self, streamed, expected)
            assert_same_segmentation(self, split, expected)

    def test_consecutive_calls_and_auditor_reset_are_isolated(self) -> None:
        first = audit_sequence("000111")
        second = audit_sequence("111000")
        self.assertEqual(first.longest_run, RunIdentity(1, 0, 0, 2, 3))
        self.assertEqual(second.longest_run, RunIdentity(1, 1, 0, 2, 3))

        auditor = RunAuditor()
        first_stream = auditor.feed("00").feed("11").finish()
        assert_same_segmentation(self, first_stream, reference_audit("0011"))

        with self.assertRaises(RunAuditError):
            auditor.feed("0")

        auditor.reset()
        second_stream = auditor.feed("11").feed("00").finish()
        assert_same_segmentation(self, second_stream, reference_audit("1100"))
        self.assertEqual(second_stream.chunk_status.chunk_calls, 2)
        self.assertEqual(second_stream.chunk_status.state_resets, 0)

    def test_invalid_bits_report_global_position(self) -> None:
        with self.assertRaises(InvalidBitError) as context:
            audit_sequence("012")
        self.assertEqual(context.exception.position, 2)

        with self.assertRaises(InvalidBitError) as context:
            audit_sequence(b"\x00\x02\x01")
        self.assertEqual(context.exception.position, 1)

        with self.assertRaises(InvalidBitError) as context:
            audit_sequence([0, 1, 7])
        self.assertEqual(context.exception.position, 2)

    def test_fixed_limit_and_automatic_rule_are_chunk_independent(self) -> None:
        sequence = "0" * 40 + "1" * 40
        for options in (
            {"long_run_limit": 10},
            {"long_run_alpha": 0.001},
            {"long_run_alpha": None},
        ):
            with self.subTest(options=options):
                expected = reference_audit(sequence, **options)
                for chunk_size in (1, 3, 7, 16, 64):
                    actual = audit_split(sequence, chunk_size, **options)
                    assert_same_segmentation(self, actual, expected)


class CliTest(unittest.TestCase):
    def test_cli_reports_chunked_longest_position(self) -> None:
        command = [
            sys.executable,
            "-m",
            "run_audit.cli",
            "01" + "0" * 64 + "10",
            "--chunk-size",
            "7",
            "--max-run-length",
            "64",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        report = json.loads(completed.stdout)
        self.assertEqual(report["valid_bit_count"], 68)
        self.assertEqual(report["run_count"], 5)
        self.assertEqual(report["longest_run"]["start"], 2)
        self.assertEqual(report["longest_run"]["end"], 65)
        self.assertEqual(report["longest_run"]["length"], 64)
        self.assertEqual(report["chunk_status"]["state_resets"], 0)
        self.assertEqual(len(report["anomaly_positions"]), 1)

    def test_cli_reads_chunk_json_from_stdin(self) -> None:
        payload = json.dumps(["01", "000", "11"])
        completed = subprocess.run(
            [sys.executable, "-m", "run_audit.cli", "--chunks-json"],
            cwd=ROOT,
            input=payload,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        report = json.loads(completed.stdout)
        self.assertEqual(report["valid_bit_count"], 7)
        self.assertEqual(report["run_count"], 4)
        self.assertEqual(report["first_run"]["bit"], 0)
        self.assertEqual(report["last_run"]["bit"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
