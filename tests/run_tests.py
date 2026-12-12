#!/usr/bin/env python3
"""Differential and contract tests for the C ULEB128/u64 implementation."""

from __future__ import annotations

import ctypes
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import reference as oracle  # noqa: E402


class Record(ctypes.Structure):
    _fields_ = [
        ("value", ctypes.c_uint64),
        ("start", ctypes.c_size_t),
        ("end", ctypes.c_size_t),
        ("length", ctypes.c_uint32),
        ("canonical", ctypes.c_uint8),
    ]


class BatchReport(ctypes.Structure):
    _fields_ = [
        ("accepted", ctypes.c_size_t),
        ("consumed", ctypes.c_size_t),
        ("first_bad_offset", ctypes.c_size_t),
        ("first_bad_start", ctypes.c_size_t),
        ("status", ctypes.c_int),
        ("error_kind", ctypes.c_int),
    ]


STATUS_BY_KIND = {
    "ok": 0,
    "truncated_tail": 1,
    "non_canonical": 2,
    "too_long": 3,
    "value_overflow": 4,
    "invalid_argument": 5,
    "output_too_small": 6,
}


class TestRunner:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.check_count = 0
        self.corpus_count = 0
        library_path = ROOT / "build" / "libuvvar.so"
        if not library_path.exists():
            subprocess.run(["make", "-C", str(ROOT), "build/libuvvar.so"], check=True)
        self.lib = ctypes.CDLL(str(library_path))
        self._configure()

    def _configure(self) -> None:
        lib = self.lib
        lib.uvvar_status_name.argtypes = [ctypes.c_int]
        lib.uvvar_status_name.restype = ctypes.c_char_p
        lib.uvvar_encoded_length.argtypes = [ctypes.c_uint64]
        lib.uvvar_encoded_length.restype = ctypes.c_size_t
        lib.uvvar_encoded_batch_length.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.uvvar_encoded_batch_length.restype = ctypes.c_size_t
        lib.uvvar_encode_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.uvvar_encode_batch.restype = ctypes.c_int
        lib.uvvar_decode_batch_values.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(BatchReport),
        ]
        lib.uvvar_decode_batch_values.restype = ctypes.c_int
        lib.uvvar_decode_batch_records.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(Record),
            ctypes.c_size_t,
            ctypes.POINTER(BatchReport),
        ]
        lib.uvvar_decode_batch_records.restype = ctypes.c_int

    def check(self, condition: bool, label: str, detail: str = "") -> None:
        self.check_count += 1
        if not condition:
            message = f"{label}: {detail}" if detail else label
            self.failures.append(message)
            print(f"FAIL {message}")

    def c_encode(self, values: list[int]) -> bytes:
        count = len(values)
        array = (ctypes.c_uint64 * max(1, count))(*values) if count else (ctypes.c_uint64 * 0)()
        required = self.lib.uvvar_encoded_batch_length(array, count)
        output = (ctypes.c_uint8 * max(1, required))()
        written = ctypes.c_size_t(0)
        status = self.lib.uvvar_encode_batch(
            array, count, output, required, ctypes.byref(written)
        )
        self.check(status == 0, "C encode batch status", f"status={status}")
        self.check(written.value == required, "C encode length", f"{written.value}!={required}")
        return bytes(output[: written.value])

    def c_decode_records(self, data: bytes) -> tuple[int, BatchReport, list[dict]]:
        size = len(data)
        input_buffer = (ctypes.c_uint8 * max(1, size))()
        if size:
            ctypes.memmove(input_buffer, data, size)
        records = (Record * max(1, size))()
        report = BatchReport()
        status = self.lib.uvvar_decode_batch_records(
            input_buffer, size, records, size, ctypes.byref(report)
        )
        accepted = int(report.accepted)
        decoded = []
        for index in range(accepted):
            record = records[index]
            decoded.append(
                {
                    "value": int(record.value),
                    "start": int(record.start),
                    "end": int(record.end),
                    "length": int(record.length),
                    "canonical": bool(record.canonical),
                    "range": [int(record.start), int(record.end)],
                }
            )
        return status, report, decoded

    def c_decode_values(self, data: bytes, count: int) -> tuple[int, BatchReport, list[int]]:
        size = len(data)
        input_buffer = (ctypes.c_uint8 * max(1, size))()
        if size:
            ctypes.memmove(input_buffer, data, size)
        values = (ctypes.c_uint64 * max(1, count))()
        report = BatchReport()
        status = self.lib.uvvar_decode_batch_values(
            input_buffer, size, values, count, ctypes.byref(report)
        )
        return status, report, [int(values[i]) for i in range(int(report.accepted))]

    def assert_matches_oracle(self, data: bytes, label: str) -> None:
        self.corpus_count += 1
        expected = oracle.decode_batch(data)
        status, report, actual_records = self.c_decode_records(data)
        expected_status = STATUS_BY_KIND[expected["error"]]

        self.check(
            status == expected_status,
            f"{label} status",
            f"data={data.hex()} c={status} py={expected_status} ({expected['error']})",
        )
        self.check(int(report.status) == expected_status, f"{label} report.status")
        self.check(
            int(report.accepted) == expected["accepted"],
            f"{label} accepted",
            f"data={data.hex()} c={report.accepted} py={expected['accepted']}",
        )
        self.check(
            int(report.consumed) == expected["consumed"],
            f"{label} consumed",
            f"data={data.hex()} c={report.consumed} py={expected['consumed']}",
        )
        expected_bad = expected["first_bad_offset"]
        actual_bad = None if report.first_bad_offset == ctypes.c_size_t(-1).value else int(
            report.first_bad_offset
        )
        self.check(
            actual_bad == expected_bad,
            f"{label} first bad offset",
            f"data={data.hex()} c={actual_bad} py={expected_bad}",
        )
        expected_start = expected["first_bad_start"]
        actual_start = None if report.first_bad_start == ctypes.c_size_t(-1).value else int(
            report.first_bad_start
        )
        self.check(
            actual_start == expected_start,
            f"{label} first bad start",
            f"data={data.hex()} c={actual_start} py={expected_start}",
        )
        if actual_records != expected["records"]:
            first_mismatch = next(
                (
                    (index, actual, expected_record)
                    for index, (actual, expected_record) in enumerate(
                        zip(actual_records, expected["records"])
                    )
                    if actual != expected_record
                ),
                (
                    min(len(actual_records), len(expected["records"])),
                    actual_records[min(len(actual_records) - 1, 0)] if actual_records else None,
                    expected["records"][min(len(expected["records"]) - 1, 0)]
                    if expected["records"]
                    else None,
                ),
            )
            self.check(
                False,
                f"{label} records",
                f"data={data.hex()[:200]} counts={len(actual_records)}/{len(expected['records'])} "
                f"first_mismatch={first_mismatch}",
            )
        else:
            self.check(True, f"{label} records")

    def test_fixed_vectors(self) -> None:
        vectors = [
            (0, "00"),
            (1, "01"),
            (2, "02"),
            (126, "7e"),
            (127, "7f"),
            (128, "8001"),
            (129, "8101"),
            (16383, "ff7f"),
            (16384, "808001"),
            (16385, "818001"),
            (2097151, "ffff7f"),
            (2097152, "80808001"),
            (268435455, "ffffff7f"),
            (268435456, "8080808001"),
            (34359738367, "ffffffff7f"),
            (34359738368, "808080808001"),
            (4398046511103, "ffffffffff7f"),
            (4398046511104, "80808080808001"),
            (562949953421311, "ffffffffffff7f"),
            (562949953421312, "8080808080808001"),
            (72057594037927935, "ffffffffffffff7f"),
            (72057594037927936, "808080808080808001"),
            (9223372036854775807, "ffffffffffffffff7f"),
            (9223372036854775808, "80808080808080808001"),
            (18446744073709551615, "ffffffffffffffffff01"),
        ]
        for value, hex_text in vectors:
            expected = bytes.fromhex(hex_text)
            encoded = self.c_encode([value])
            self.check(encoded == expected, f"fixed encode {value}", f"{encoded.hex()} != {hex_text}")
            self.assert_matches_oracle(expected, f"fixed decode {value}")

    def test_small_domain_and_random(self) -> None:
        values = list(range(20001))
        encoded = self.c_encode(values)
        expected_stream = b"".join(oracle.encode_one(value) for value in values)
        self.check(encoded == expected_stream, "0..20000 encode")
        status, report, records = self.c_decode_records(encoded)
        self.check(status == 0 and report.accepted == len(values), "0..20000 decode")
        self.check([record["value"] for record in records] == values, "0..20000 values")

        rng = random.Random(50046)
        random_values = [rng.getrandbits(64) for _ in range(120_000)]
        random_values += [rng.randrange(0, 1_000_000) for _ in range(80_000)]
        encoded = self.c_encode(random_values)
        expected_stream = b"".join(oracle.encode_one(value) for value in random_values)
        self.check(encoded == expected_stream, "random batch encode")
        self.assert_matches_oracle(encoded, "random canonical batch")

        status, report, decoded_values = self.c_decode_values(encoded, len(random_values))
        self.check(status == 0 and report.accepted == len(random_values), "random value API")
        self.check(decoded_values == random_values, "random value roundtrip")

    def test_empty_repeat_and_concatenation(self) -> None:
        empty_encoded = self.c_encode([])
        self.check(empty_encoded == b"", "empty encode")
        self.assert_matches_oracle(b"", "empty batch")

        batches = [
            [],
            [0],
            [1, 2],
            [127, 128],
            [16384, 2**31, 2**40],
            [2**63 - 1, 2**63, oracle.U64_MAX],
            [0, 0, 0, oracle.U64_MAX, 1],
            [random.Random(i).getrandbits(64) for i in range(37)],
        ]
        encoded_batches = [self.c_encode(batch) for batch in batches]
        concatenated = b"".join(encoded_batches)
        expected_values = [value for batch in batches for value in batch]
        status, report, records = self.c_decode_records(concatenated)
        self.check(status == 0, "concatenated batches decode status", str(status))
        self.check(report.accepted == len(expected_values), "concatenated count")
        self.check([record["value"] for record in records] == expected_values,
                    "concatenated values/order")
        expected_offset = 0
        for record, value in zip(records, expected_values):
            length = oracle.encoded_length(value)
            self.check(record["start"] == expected_offset, "concat start",
                        f"{record['start']} != {expected_offset}")
            self.check(record["end"] == expected_offset + length, "concat end")
            self.check(record["length"] == length, "concat length")
            expected_offset += length
        self.check(expected_offset == len(concatenated), "concat total range")

        first_records = records
        for repetition in range(5):
            repeated_status, repeated_report, repeated_records = self.c_decode_records(concatenated)
            self.check(repeated_status == 0, "repeated concatenated decode status")
            self.check(repeated_report.accepted == len(expected_values), "repeated concatenated count")
            self.check(repeated_records == first_records, f"repeated concatenated records {repetition}")
            self.assert_matches_oracle(concatenated, f"repeated concatenated oracle {repetition}")

    def test_arbitrary_splits_are_stateless(self) -> None:
        values = [0, 1, 127, 128, 16384, 2**31, 2**40, 2**63, oracle.U64_MAX, 999, 123456]
        stream = b"".join(oracle.encode_one(value) for value in values)
        full = oracle.decode_batch(stream)
        self.check(full["ok"] and full["accepted"] == len(values), "split fixture")

        for split in range(len(stream) + 1):
            self.assert_matches_oracle(stream[:split], f"prefix split {split}")
            self.assert_matches_oracle(stream[split:], f"suffix split {split}")

    def test_byte_corpus(self) -> None:
        for byte in range(256):
            self.assert_matches_oracle(bytes([byte]), f"single byte {byte}")

        for first in range(256):
            for second in range(256):
                self.assert_matches_oracle(bytes([first, second]), f"pair {first:02x}{second:02x}")

        boundary_values = [
            0, 1, 127, 128, 16383, 16384, 2**21 - 1, 2**21, 2**28 - 1, 2**28,
            2**35 - 1, 2**35, 2**42 - 1, 2**42, 2**49 - 1, 2**49,
            2**56 - 1, 2**56, 2**63 - 1, 2**63, oracle.U64_MAX,
        ]
        for value in boundary_values:
            encoded = oracle.encode_one(value)
            for prefix_length in range(1, len(encoded)):
                self.assert_matches_oracle(encoded[:prefix_length],
                                           f"truncated prefix of {value}")
            for form in oracle.noncanonical_forms(value):
                self.assert_matches_oracle(form, f"noncanonical form of {value}")
                status, report, _ = self.c_decode_records(form)
                self.check(status in (2, 3, 4), "noncanonical rejected",
                            f"value={value} form={form.hex()} status={status}")

        rng = random.Random(500460046)
        for index in range(30_000):
            length = rng.randrange(0, 41)
            data = rng.randbytes(length)
            self.assert_matches_oracle(data, f"random byte fuzz {index}")

    def test_mixed_failure_streams(self) -> None:
        valid_prefix = oracle.encode_one(0) + oracle.encode_one(1) + oracle.encode_one(oracle.U64_MAX)
        truncated_tail = valid_prefix + b"\x80\x80"
        expected = oracle.decode_batch(truncated_tail)
        self.check(not expected["ok"] and expected["error"] == "truncated_tail",
                    "mixed truncation oracle")
        self.assert_matches_oracle(truncated_tail, "valid records plus truncated tail")
        status, report, records = self.c_decode_records(truncated_tail)
        self.check(status == 1 and report.accepted == 3, "truncated tail no partial")
        self.check(report.first_bad_start == len(valid_prefix), "truncation record start")
        self.check(report.first_bad_offset == len(truncated_tail), "truncation EOF offset")
        self.check([record["value"] for record in records] == [0, 1, oracle.U64_MAX],
                    "truncated prefix values")

        bad_one = oracle.noncanonical_forms(1)[0]
        interleaved = oracle.encode_one(1) + bad_one + oracle.encode_one(2)
        self.assert_matches_oracle(interleaved, "bad record between valid records")
        status, report, records = self.c_decode_records(interleaved)
        self.check(status == 2 and report.accepted == 1, "strict stop before crossed record")
        self.check(report.first_bad_start == 1, "interleaved bad start")
        self.check(report.first_bad_offset == 2, "interleaved decisive offset")
        self.check([record["value"] for record in records] == [1], "no crossing decode")

        same_value_forms = [
            (0, b"\x80\x00"),
            (0, b"\x80\x80\x00"),
            (1, b"\x81\x00"),
            (127, b"\xff\x00"),
            (128, b"\x80\x81\x00"),
            (2**63 - 1, b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00"),
        ]
        for value, form in same_value_forms:
            canonical = oracle.encode_one(value)
            self.check(self.c_encode([value]) == canonical, f"canonical range for {value}")
            self.assert_matches_oracle(form, f"same value changed range {value}")
            status, _, _ = self.c_decode_records(form)
            self.check(status != 0, "same numeric value but changed range fails",
                        f"value={value} form={form.hex()} status={status}")


def main() -> int:
    started = time.time()
    runner = TestRunner()
    runner.test_fixed_vectors()
    runner.test_small_domain_and_random()
    runner.test_empty_repeat_and_concatenation()
    runner.test_arbitrary_splits_are_stateless()
    runner.test_byte_corpus()
    runner.test_mixed_failure_streams()

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    report = {
        "uid": "5-0046",
        "component": "strict-uvarint-u64",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 3),
        "checks": runner.check_count,
        "corpus_cases": runner.corpus_count,
        "failures": runner.failures[:100],
        "passed": not runner.failures,
        "library": str(ROOT / "build" / "libuvvar.so"),
        "record_size_bytes": ctypes.sizeof(Record),
    }
    (artifacts / "test-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        f"tests: checks={runner.check_count} corpus={runner.corpus_count} "
        f"failures={len(runner.failures)} elapsed={report['elapsed_seconds']}s"
    )
    if runner.failures:
        print("TESTS FAILED")
        return 1
    print("ALL DIFFERENTIAL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
