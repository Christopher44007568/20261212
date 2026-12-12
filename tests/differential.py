#!/usr/bin/env python3
"""Differential checks for the native domain-label codec.

The oracle is Python's strict standard-library ``punycode`` codec. The native
CLI is tested end to end, including JSON ranges and batch continuation after
damaged labels.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "dlc"
ARTIFACTS = ROOT / "artifacts"


def run_cli(command: list[str], data: bytes) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI), *command],
        input=data,
        capture_output=True,
        check=False,
        timeout=120,
    )


def expected_ascii(label: str) -> str:
    if all(ord(c) < 0x80 for c in label):
        return label
    return "xn--" + label.encode("punycode").decode("ascii")


def make_text(labels: list[str]) -> tuple[str, list[tuple[int, int, int, int]]]:
    spans: list[tuple[int, int, int, int]] = []
    byte_offset = 0
    codepoint_offset = 0
    for label in labels:
        encoded = label.encode("utf-8")
        spans.append((
            byte_offset,
            byte_offset + len(encoded),
            codepoint_offset,
            codepoint_offset + len(label),
        ))
        byte_offset += len(encoded) + 1
        codepoint_offset += len(label) + 1
    return "\n".join(labels) + "\n", spans


def load_json_output(result: subprocess.CompletedProcess[str]) -> dict:
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"CLI did not emit JSON: rc={result.returncode} "
            f"stderr={result.stderr[:1000]} stdout={result.stdout[:1000]}"
        ) from exc


def assert_encode_batch(labels: list[str], *, policy: str = "identity",
                        scan_mode: str = "labels",
                        expected_rc: int = 0) -> dict:
    text, spans = make_text(labels)
    result = run_cli(
        ["encode", "--mode", scan_mode, "--policy", policy, "--format", "json"],
        text.encode("utf-8"),
    )
    envelope = load_json_output(result)
    assert result.returncode == expected_rc, (
        result.returncode, result.stderr, envelope.get("summary")
    )
    records = envelope["records"]
    assert len(records) == len(labels), (len(records), len(labels))

    for index, (label, span, record) in enumerate(zip(labels, spans, records)):
        start_byte, end_byte, start_cp, end_cp = span
        wanted_ascii = expected_ascii(label)
        assert record["label_index"] == index, record
        assert record["item_index"] == index, record
        assert record["status"] == "valid", (label, record)
        assert record["error"] is None, (label, record["error"])
        assert record["ascii_text"] == wanted_ascii, (
            label, record["ascii_text"], wanted_ascii
        )
        assert record["original_codepoints"] == [ord(c) for c in label], label
        assert record["codepoint_count"] == len(label)
        assert record["consumed_range"] == {
            "start_byte": start_byte,
            "end_byte": end_byte,
            "start_codepoint": start_cp,
            "end_codepoint": end_cp,
            "unit": "utf8_byte",
        }, (label, record["consumed_range"])
        assert record["illegal_position"] is None
        assert record["roundtrip_verified"] is True
        assert record["canonical_ascii"] is True

    assert envelope["empty_input"] is False
    summary = envelope["summary"]
    assert summary["label_count"] == len(labels)
    assert summary["valid_count"] == len(labels)
    assert summary["invalid_count"] == 0
    return envelope


def assert_decode_batch(labels: list[str], *, policy: str = "identity") -> None:
    ace_labels = [expected_ascii(label) for label in labels]
    text, spans = make_text(ace_labels)
    result = run_cli(
        ["decode", "--mode", "labels", "--policy", policy, "--format", "json"],
        text.encode("ascii"),
    )
    envelope = load_json_output(result)
    assert result.returncode == 0, (result.returncode, result.stderr)
    records = envelope["records"]
    assert len(records) == len(labels)
    for label, ace, span, record in zip(labels, ace_labels, spans, records):
        assert record["status"] == "valid", (ace, record)
        restored = "".join(chr(cp) for cp in record["original_codepoints"])
        assert restored == label, (ace, restored, label)
        assert record["restored_text"] == label
        assert record["canonical_ascii_text"] == ace
        assert record["ascii_text"] == ace
        assert record["roundtrip_verified"] is True
        assert record["consumed_range"] == {
            "start_byte": span[0], "end_byte": span[1],
            "start_codepoint": span[2], "end_codepoint": span[3],
            "unit": "utf8_byte",
        }


def edge_labels() -> list[str]:
    return [
        "a", "A", "0", "-", "x-", "-x", "a-b_c",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
        "a" * 63,
        "a" * 1000,
        "长" * 500,
        "😀" * 200,
        "中", "中国", "中国政府", "日本語", "한글", " 한국 ",
        "É", "é", "Ü", "ß", "fäß", "München", "Bücher",
        "Ελληνικά", "Русский", "עברית", "العربية", "हिन्दी",
        "😀", "😍", "🚀", "𝕏", "𠀀",
        "a中国b", "Case-Émoji-😀",
        "重复.标签".replace(".", ""),
        "重复标签", "重复标签",
    ]


def random_labels(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    scripts = [
        (0x20, 0x7E), (0xA0, 0xFF), (0x3040, 0x30FF),
        (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0x0370, 0x03FF),
        (0x0400, 0x04FF), (0x0590, 0x05FF), (0x0600, 0x06FF),
        (0x0900, 0x097F), (0x1F600, 0x1F64F), (0x1D400, 0x1D7FF),
    ]
    labels: list[str] = []
    for index in range(count):
        length = rng.randint(1, 32)
        chars: list[str] = []
        for position in range(length):
            low, high = scripts[rng.randrange(len(scripts))]
            codepoint = rng.randint(low, high)
            if 0xD800 <= codepoint <= 0xDFFF:
                codepoint = 0x4E00 + codepoint % 2000
            chars.append(chr(codepoint))
        label = "".join(chars)
        if index % 17 == 0:
            label = label.upper()
        if index % 23 == 0:
            label = label.lower()
        labels.append(label)
    labels.extend(["随机批量", "随机批量", "Aé", "Aé"])
    return labels


def test_main_roundtrip_and_oracle() -> None:
    labels = edge_labels() + random_labels(5000, 50042)
    envelope = assert_encode_batch(labels)
    assert_decode_batch(labels)
    report = {
        "check": "main-differential-roundtrip",
        "labels": len(labels),
        "encode_valid": envelope["summary"]["valid_count"],
        "decode_labels": len(labels),
        "oracle": "python3.12 encodings.punycode",
        "passed": True,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "differential-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"PASS main differential: {len(labels)} labels encode/decode")


def test_chunk_and_repeated_calls() -> None:
    labels = random_labels(1200, 4242)
    assert_encode_batch(labels)
    assert_decode_batch(labels)

    rng = random.Random(99)
    chunks: list[list[str]] = []
    position = 0
    while position < len(labels):
        size = rng.randint(1, 137)
        chunks.append(labels[position:position + size])
        position += size

    encoded_chunks: list[list[str]] = []
    for chunk in chunks:
        envelope = assert_encode_batch(chunk)
        encoded_chunks.append([r["ascii_text"] for r in envelope["records"]])
        assert_decode_batch(chunk)

    interleaved_a = labels[:300]
    interleaved_b = labels[300:600]
    first_a = assert_encode_batch(interleaved_a)
    assert_encode_batch(interleaved_b)
    second_a = assert_encode_batch(interleaved_a)
    assert [r["ascii_text"] for r in first_a["records"]] == \
           [r["ascii_text"] for r in second_a["records"]]

    print(f"PASS chunk/cross-call isolation: {len(chunks)} chunks, "
          f"{sum(map(len, chunks))} labels, repeated A batch identical")


def test_domain_boundaries_and_duplicates() -> None:
    domains = [
        "中国.Example.COM",
        "a-b.example.org",
        "重复.重复.标签",
        "x.中国",
        "mail.🧡.example",
        "中国.Example.COM",
        "a.b.c",
    ]
    raw = "\n".join(domains) + "\n"
    result = run_cli(
        ["encode", "--mode", "domains", "--policy", "identity", "--format", "json"],
        raw.encode("utf-8"),
    )
    envelope = load_json_output(result)
    assert result.returncode == 0, result.stderr
    records = envelope["records"]

    expected: list[tuple[int, int, str, int, int, int, int]] = []
    byte_cursor = 0
    cp_cursor = 0
    for item_index, domain in enumerate(domains):
        domain_bytes = domain.encode("utf-8")
        label_start_byte = byte_cursor
        label_start_cp = cp_cursor
        parts = domain.split(".")
        local_byte = 0
        local_cp = 0
        for label_index, label in enumerate(parts):
            encoded = label.encode("utf-8")
            expected.append((
                item_index, label_index, label,
                label_start_byte + local_byte,
                label_start_byte + local_byte + len(encoded),
                label_start_cp + local_cp,
                label_start_cp + local_cp + len(label),
            ))
            local_byte += len(encoded) + 1
            local_cp += len(label) + 1
        byte_cursor += len(domain_bytes) + 1
        cp_cursor += len(domain) + 1

    assert len(records) == len(expected)
    for record, wanted in zip(records, expected):
        item_index, label_index, label, sb, eb, sc, ec = wanted
        assert record["item_index"] == item_index
        assert record["label_index"] == label_index
        assert record["input"] == label
        assert record["ascii_text"] == expected_ascii(label)
        assert record["consumed_range"] == {
            "start_byte": sb, "end_byte": eb,
            "start_codepoint": sc, "end_codepoint": ec,
            "unit": "utf8_byte",
        }, (label, record["consumed_range"], wanted)

    duplicate_domain_records = [
        r for r in records
        if r["input"] == "中国" and r["item_index"] in {0, 5}
        and r["label_index"] == 0
    ]
    assert len(duplicate_domain_records) == 2
    assert {r["item_index"] for r in duplicate_domain_records} == {0, 5}
    print("PASS domain dot boundaries, label indices, duplicate domains")


def test_empty_and_damaged_tail() -> None:
    empty_result = run_cli(
        ["encode", "--mode", "labels", "--format", "json"], b"")
    envelope = load_json_output(empty_result)
    assert empty_result.returncode == 0
    assert envelope["empty_input"] is True
    assert envelope["records"] == []
    assert envelope["summary"]["label_count"] == 0

    blank_result = run_cli(
        ["encode", "--mode", "labels", "--policy", "identity", "--format", "json"],
        b"\n",
    )
    blank_envelope = load_json_output(blank_result)
    assert blank_result.returncode == 2
    assert blank_envelope["summary"]["empty_label_count"] == 1
    assert blank_envelope["records"][0]["empty_input"] is True
    assert blank_envelope["records"][0]["illegal_position"]["code"] == "dlc_empty_label"

    damaged = b"ok\n\xff\xfe\nxn--!\nvalid-label\n"
    result = run_cli(
        ["decode", "--mode", "labels", "--policy", "identity", "--format", "jsonl"],
        damaged,
    )
    assert result.returncode == 2
    records = [json.loads(line) for line in result.stdout.splitlines() if line]
    assert len(records) == 4
    assert [r["label_index"] for r in records] == [0, 1, 2, 3]
    assert records[0]["status"] == "valid"
    assert records[1]["status"] == "invalid"
    assert records[1]["illegal_position"]["byte_offset"] == 0
    assert records[2]["status"] == "invalid"
    assert records[2]["illegal_position"]["byte_offset"] == 4
    assert records[3]["status"] == "valid"
    assert records[3]["ascii_text"] == "valid-label"

    trailing_dot = run_cli(
        ["encode", "--mode", "domains", "--policy", "identity", "--format", "jsonl"],
        b"example.com.\n",
    )
    tail_records = [json.loads(line) for line in trailing_dot.stdout.splitlines()]
    assert len(tail_records) == 3
    assert tail_records[-1]["label_index"] == 2
    assert tail_records[-1]["empty_input"] is True
    assert tail_records[-1]["consumed_range"] == {
        "start_byte": 12, "end_byte": 12,
        "start_codepoint": 12, "end_codepoint": 12, "unit": "utf8_byte",
    }
    print("PASS empty input, blank label, damaged-label continuation and tail dot")


def main() -> int:
    if not CLI.exists():
        print(f"missing {CLI}; run make first", file=sys.stderr)
        return 2
    test_main_roundtrip_and_oracle()
    test_chunk_and_repeated_calls()
    test_domain_boundaries_and_duplicates()
    test_empty_and_damaged_tail()
    print("differential suite passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
