#!/usr/bin/env python3
"""End-to-end acceptance checks for the RTMP chunk parser."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BUILD = ROOT / "build"
CLI = BUILD / "rtmp-chunk"
TEST = BUILD / "rtmp-test"
BENCH = BUILD / "rtmp-bench"

THROUGHPUT_MBPS = 250.0
STATE_LIMIT_BYTES = 128 * 1024
SPLIT_BLOCKS = [1, 2, 3, 7, 13, 64, 128, 129, 257, 4096, 65536]


class FixtureWriter:
    def __init__(self) -> None:
        self.data = bytearray()

    def u8(self, value: int) -> None:
        self.data.append(value & 0xFF)

    def be16(self, value: int) -> None:
        self.data.extend(((value >> 8) & 0xFF, value & 0xFF))

    def le16(self, value: int) -> None:
        self.data.extend((value & 0xFF, (value >> 8) & 0xFF))

    def be24(self, value: int) -> None:
        self.data.extend(((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF))

    def be32(self, value: int) -> None:
        self.data.extend(
            ((value >> 24) & 0xFF, (value >> 16) & 0xFF,
             (value >> 8) & 0xFF, value & 0xFF)
        )

    def le32(self, value: int) -> None:
        self.data.extend(
            (value & 0xFF, (value >> 8) & 0xFF,
             (value >> 16) & 0xFF, (value >> 24) & 0xFF)
        )

    def basic(self, fmt: int, csid: int) -> None:
        if csid < 64:
            self.u8((fmt << 6) | csid)
        elif csid <= 319:
            self.u8(fmt << 6)
            self.u8(csid - 64)
        else:
            self.u8((fmt << 6) | 1)
            self.le16(csid - 64)

    def type0(
        self,
        csid: int,
        timestamp: int,
        length: int,
        message_type: int,
        message_stream_id: int,
        payload: bytes = b"",
        chunk_size: int = 128,
    ) -> None:
        self.basic(0, csid)
        self.be24(0xFFFFFF if timestamp >= 0xFFFFFF else timestamp)
        self.be24(length)
        self.u8(message_type)
        self.le32(message_stream_id)
        if timestamp >= 0xFFFFFF:
            self.be32(timestamp)

        # Complete fixtures provide exactly ``length`` payload bytes. The
        # truncated-payload negative case deliberately provides fewer bytes;
        # serialize only those bytes and let the parser report the tail.
        offset = 0
        while offset < len(payload):
            take = min(chunk_size, len(payload) - offset)
            if offset > 0:
                self.basic(3, csid)
            self.data.extend(payload[offset : offset + take])
            offset += take


def write_sample_fixture() -> Path:
    writer = FixtureWriter()
    rng_state = 50032

    def random() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng_state

    csids = [3, 4, 5, 6, 64, 319, 365, 65599]
    types = [1, 3, 4, 8, 9, 18, 20, 22, 0x7F]

    # A valid Set Chunk Size control message leaves the default 128-byte size.
    writer.type0(2, 0, 4, 1, 0, (128).to_bytes(4, "big"))

    # Empty messages, extended timestamps, unknown types, and all basic encodings.
    for cycle in range(180):
        for index, csid in enumerate(csids):
            if cycle % 17 == 0 and index == 0:
                length = 0
                payload = b""
            else:
                length = 1 + random() % 4096
                payload = bytes((random() & 0xFF) for _ in range(length))
            message_type = types[(cycle + index) % len(types)]
            timestamp = 20_000_000 + cycle * 1009 + index * 137
            writer.type0(
                csid,
                timestamp,
                length,
                message_type,
                1000 + index,
                payload,
            )

    # One large message exercises many Type 3 fragments and global offsets.
    large = bytes((i * 131 + 17) & 0xFF for i in range(200_000))
    writer.type0(4, 20_500_000, len(large), 9, 4242, large)

    path = ARTIFACTS / "rtmp-sample.bin"
    path.write_bytes(writer.data)
    return path


def run_command(command: list[str], log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if log_path is not None:
        log_path.write_text(
            "$ " + " ".join(command) + "\n\nSTDOUT:\n" + completed.stdout +
            "\nSTDERR:\n" + completed.stderr +
            f"\nRETURN CODE: {completed.returncode}\n",
            encoding="utf-8",
        )
    return completed


def parse_jsonl(output: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(output.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record.get("record_type") == "chunk":
            records.append(record)
        elif record.get("record_type") == "error":
            raise AssertionError(f"unexpected error record on line {line_number}: {record}")
    return records


def check_fragment_equivalence(sample_path: Path) -> dict[str, Any]:
    canonical_command = [
        str(CLI), "--connection", "acceptance-conn", "--generation", "11",
        "--read-block", str(1 << 20), str(sample_path),
    ]
    canonical_jsonl = ARTIFACTS / "sample-canonical.jsonl"
    canonical_log = ARTIFACTS / "sample-canonical.log"
    with canonical_jsonl.open("wb") as output_file:
        canonical_process = subprocess.run(
            canonical_command,
            cwd=ROOT,
            stdout=output_file,
            stderr=subprocess.PIPE,
            check=False,
        )
    canonical_log.write_bytes(
        b"$ " + " ".join(canonical_command).encode() + b"\n\nSTDERR:\n" +
        canonical_process.stderr +
        f"\nRETURN CODE: {canonical_process.returncode}\n".encode(),
    )
    if canonical_process.returncode != 0:
        raise AssertionError(f"canonical CLI run failed: {canonical_process.stderr.decode()}")
    canonical_bytes = canonical_jsonl.read_bytes()
    expected = parse_jsonl(canonical_bytes.decode("utf-8"))

    split_reports: list[dict[str, Any]] = []
    for block in SPLIT_BLOCKS:
        command = [
            str(CLI), "--connection", "acceptance-conn", "--generation", "11",
            "--read-block", str(block), str(sample_path),
        ]
        completed = run_command(command)
        if completed.returncode != 0:
            raise AssertionError(f"split run failed for block={block}: {completed.stderr}")
        if completed.stdout != canonical_bytes.decode("utf-8"):
            raise AssertionError(
                f"split block {block} produced different JSONL bytes from the large-block run"
            )
        split_reports.append({"block_bytes": block, "records": len(expected), "matched": True})

    offset = 0
    saw_extended = False
    saw_unknown = False
    saw_empty = False
    boundaries: set[str] = set()
    csids: set[int] = set()
    for record in expected:
        if record["offset"] != offset:
            raise AssertionError(
                f"offset discontinuity at sequence {record['sequence']}: "
                f"expected {offset}, got {record['offset']}"
            )
        if record["header_end"] - record["offset"] != record["header_length"]:
            raise AssertionError("header range/length mismatch")
        if record["payload_offset"] != record["header_end"]:
            raise AssertionError("payload does not follow header")
        if record["payload_end"] - record["payload_offset"] != record["payload_length"]:
            raise AssertionError("payload range/length mismatch")
        offset = record["payload_end"]
        saw_extended |= bool(record["extended_timestamp"])
        saw_unknown |= not record["message_type_known"]
        saw_empty |= bool(record["empty_message"])
        boundaries.add(record["message_boundary"])
        csids.add(int(record["csid"]))
        if record["connection_id"] != "acceptance-conn" or record["connection_generation"] != 11:
            raise AssertionError("connection identity was not attached consistently")

    sample_bytes = sample_path.stat().st_size
    if offset != sample_bytes:
        raise AssertionError(f"framed end {offset} != file size {sample_bytes}")
    if not saw_extended or not saw_unknown or not saw_empty:
        raise AssertionError("fixture did not exercise extended/unknown/empty cases")
    if not {"first", "middle", "last", "single"}.issubset(boundaries):
        raise AssertionError(f"missing message boundaries: {sorted(boundaries)}")
    if not {3, 64, 319, 365, 65599}.issubset(csids):
        raise AssertionError(f"missing basic-header stream encodings: {sorted(csids)}")

    return {
        "passed": True,
        "sample_bytes": sample_bytes,
        "chunk_records": len(expected),
        "split_block_sizes": SPLIT_BLOCKS,
        "split_runs": split_reports,
        "offset_framing_verified": True,
        "extended_timestamp_records": saw_extended,
        "unknown_message_type_records": saw_unknown,
        "empty_message_records": saw_empty,
        "boundaries": sorted(boundaries),
        "csids": sorted(csids),
    }


def check_negative_cases() -> list[dict[str, Any]]:
    cases = [
        ("truncated_header", b"\x00", "truncated_header", 1),
        ("type3_without_header", b"\xc3", "type3_without_header", 0),
        (
            "truncated_payload",
            _truncated_payload_fixture(),
            "truncated_payload",
            15,
        ),
        (
            "invalid_chunk_size",
            _invalid_chunk_size_fixture(),
            "invalid_chunk_size",
            12,
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, payload, expected_code, expected_offset in cases:
        path = ARTIFACTS / f"negative-{name}.bin"
        path.write_bytes(payload)
        completed = run_command([
            str(CLI), "--connection", "negative-conn", "--generation", "3",
            "--read-block", "64", str(path),
        ])
        error_line = ""
        for line in reversed(completed.stdout.splitlines()):
            if line.strip():
                error_line = line
                break
        try:
            error = json.loads(error_line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{name}: no JSON error line: {completed.stdout!r}") from exc
        passed = (
            completed.returncode == 1
            and error.get("record_type") == "error"
            and error.get("code_name") == expected_code
            and int(error.get("offset", -1)) == expected_offset
            and error.get("connection_id") == "negative-conn"
            and error.get("connection_generation") == 3
        )
        results.append({
            "name": name,
            "passed": passed,
            "returncode": completed.returncode,
            "error": error,
        })
        if not passed:
            raise AssertionError(f"negative case {name} failed: {results[-1]}")
    return results


def _truncated_payload_fixture() -> bytes:
    writer = FixtureWriter()
    writer.type0(3, 0, 10, 9, 1, b"\x09\x08\x07")
    return bytes(writer.data)


def _invalid_chunk_size_fixture() -> bytes:
    writer = FixtureWriter()
    writer.type0(2, 0, 4, 1, 0, (1).to_bytes(4, "big"))
    return bytes(writer.data)


def main() -> int:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "schema": "rtmp-chunk-acceptance/1",
        "started_at": started,
        "python": sys.version.split()[0],
        "thresholds": {
            "throughput_mbps_decimal": THROUGHPUT_MBPS,
            "parser_state_bytes_max_exclusive": STATE_LIMIT_BYTES,
        },
        "gates": {},
    }

    try:
        build = run_command(["make", "all"], ARTIFACTS / "build.log")
        report["gates"]["build"] = {
            "passed": build.returncode == 0,
            "returncode": build.returncode,
            "log": str(ARTIFACTS / "build.log"),
        }
        if build.returncode != 0:
            raise AssertionError("make all failed")

        unit = run_command([str(TEST)], ARTIFACTS / "unit-test.log")
        unit_output = (ARTIFACTS / "unit-test.log").read_text(encoding="utf-8")
        report["gates"]["unit_tests"] = {
            "passed": unit.returncode == 0 and "all checks passed" in unit_output,
            "returncode": unit.returncode,
            "log": str(ARTIFACTS / "unit-test.log"),
        }
        if unit.returncode != 0:
            raise AssertionError("unit tests failed")

        asan = run_command(["make", "asan-test"], ARTIFACTS / "asan-test.log")
        report["gates"]["asan_ubsan"] = {
            "passed": asan.returncode == 0,
            "returncode": asan.returncode,
            "log": str(ARTIFACTS / "asan-test.log"),
        }
        if asan.returncode != 0:
            raise AssertionError("ASan/UBSan tests failed")

        benchmark_completed = run_command(
            [str(BENCH), "--mb", "64", "--rounds", "3"],
            ARTIFACTS / "benchmark-run.log",
        )
        if benchmark_completed.returncode != 0:
            raise AssertionError("benchmark failed")
        benchmark = json.loads(benchmark_completed.stdout)
        (ARTIFACTS / "benchmark-report.json").write_text(
            json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report["benchmark"] = benchmark
        report["gates"]["throughput_and_state"] = {
            "passed": bool(benchmark["passed"]),
            "best_mbps": benchmark["best_mbps"],
            "median_mbps": benchmark["median_mbps"],
            "parser_state_bytes": benchmark["parser_state_bytes"],
        }
        if not benchmark["passed"]:
            raise AssertionError("performance or state gate failed")

        sample_path = write_sample_fixture()
        fragmentation = check_fragment_equivalence(sample_path)
        report["fragmentation"] = fragmentation
        report["gates"]["fragment_equivalence"] = {"passed": True}

        negatives = check_negative_cases()
        report["negative_cases"] = negatives
        report["gates"]["error_locations"] = {"passed": True, "cases": len(negatives)}

    except Exception as exc:  # noqa: BLE001 - acceptance must record failure
        report["ok"] = False
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        output = ARTIFACTS / "acceptance-report.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"ACCEPTANCE FAILED: {report['fatal_error']}")
        print(f"report: {output}")
        return 1

    report["ok"] = all(bool(gate.get("passed")) for gate in report["gates"].values())
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    output = ARTIFACTS / "acceptance-report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("Build: PASS")
    print("Unit tests: PASS")
    print("ASan/UBSan: PASS")
    print(
        f"Benchmark: PASS best={benchmark['best_mbps']:.1f} MB/s "
        f"median={benchmark['median_mbps']:.1f} MB/s "
        f"state={benchmark['parser_state_bytes']} bytes"
    )
    print(
        f"Fragment equivalence: PASS records={fragmentation['chunk_records']} "
        f"bytes={fragmentation['sample_bytes']} splits={len(SPLIT_BLOCKS)}"
    )
    print(f"Error locations: PASS cases={len(negatives)}")
    print(f"Acceptance report: {output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
