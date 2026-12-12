#!/usr/bin/env python3
"""End-to-end contract tests for the addrnorm command line interface."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "addrnorm"


def run_cli(args: list[str], payload: str | bytes = "") -> subprocess.CompletedProcess[str]:
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    return subprocess.run(
        [str(CLI), *args],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class CliContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CLI.exists():
            raise unittest.SkipTest("build/addrnorm is missing; run make first")

    def test_json_array_records_include_required_fields(self) -> None:
        cases = [
            "192.168.1.1",
            "2001:0db8::1",
            "::ffff:192.0.2.1",
            "::ffff:c000:201",
            "192.168.1.256",
            ":::1",
            "",
        ]
        result = run_cli(["json-array"], json.dumps(cases))
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        records = json.loads(result.stdout.decode())
        self.assertEqual([record["index"] for record in records], list(range(len(cases))))

        expected = [
            ("ipv4", "192.168.1.1", 1, False),
            ("ipv6", "2001:db8::1", 2, False),
            ("ipv4_mapped", "::ffff:192.0.2.1", 3, True),
            ("ipv4_mapped", "::ffff:192.0.2.1", 3, True),
        ]
        for record, (family, canonical, code, mapped) in zip(records[:4], expected):
            self.assertTrue(record["ok"])
            self.assertEqual(record["family"], family)
            self.assertEqual(record["address_family"], family)
            self.assertEqual(record["family_code"], code)
            self.assertEqual(record["canonical"], canonical)
            self.assertEqual(record["canonical_text"], canonical)
            self.assertEqual(record["identity"], f"{family}:{canonical}")
            self.assertEqual(record["identity_status"], "resolved")
            self.assertEqual(record["ipv4_mapped"], mapped)
            self.assertIsNotNone(record["identity_key_hex"])
            self.assertIsNone(record["parse_error"])

        invalid = records[4:]
        self.assertEqual([record["ok"] for record in invalid], [False, False, False])
        self.assertEqual([record["family"] for record in invalid], ["unknown"] * 3)
        self.assertEqual([record["canonical"] for record in invalid], [None] * 3)
        self.assertEqual([record["identity_status"] for record in invalid], ["invalid"] * 3)
        self.assertEqual(invalid[0]["parse_error"]["code"], "ipv4_octet_out_of_range")
        self.assertEqual(invalid[1]["parse_error"]["code"], "ipv6_empty_group")
        self.assertEqual(invalid[2]["parse_error"]["code"], "empty_input")

    def test_empty_json_array_and_empty_line_batch(self) -> None:
        empty_array = run_cli(["json-array"], "[]")
        self.assertEqual(empty_array.returncode, 0)
        self.assertEqual(json.loads(empty_array.stdout.decode()), [])

        empty_lines = run_cli(["--format", "json"])
        self.assertEqual(empty_lines.returncode, 0)
        document = json.loads(empty_lines.stdout.decode())
        self.assertEqual(document["records"], [])
        self.assertEqual(document["summary"]["input_count"], 0)
        self.assertEqual(document["summary"]["error_count"], 0)

    def test_jsonl_matches_json_array_and_duplicates_share_identity(self) -> None:
        cases = [
            "192.0.2.1",
            "192.0.2.1",
            "2001:db8:0:0:0:0:0:1",
            "2001:db8::1",
            "::ffff:c000:0201",
            "::ffff:192.0.2.1",
            "192.0.2.256",
        ]
        array_result = run_cli(["json-array"], json.dumps(cases))
        array_records = json.loads(array_result.stdout.decode())

        line_result = run_cli(["--format", "jsonl"], "\n".join(cases) + "\n")
        self.assertEqual(line_result.returncode, 0, line_result.stderr.decode())
        line_records = [json.loads(line) for line in line_result.stdout.decode().splitlines()]
        self.assertEqual(line_records, array_records)

        self.assertEqual(array_records[0]["identity_key_hex"], array_records[1]["identity_key_hex"])
        self.assertEqual(array_records[2]["identity_key_hex"], array_records[3]["identity_key_hex"])
        self.assertEqual(array_records[4]["identity_key_hex"], array_records[5]["identity_key_hex"])
        self.assertNotEqual(array_records[0]["identity_key_hex"],
                            array_records[5]["identity_key_hex"])

    def test_consecutive_sharded_batches_match_per_item(self) -> None:
        cases = [
            "10.0.0.1", "2001:db8::1", "::ffff:10.0.0.1", "bad",
            "10.0.0.2", "2001:db8::2", "::ffff:10.0.0.2", "1.2.3.256",
        ]
        shards = [cases[0:3], cases[3:6], cases[6:8]]
        concatenated: list[dict] = []
        for shard in shards:
            result = run_cli(["json-array"], json.dumps(shard))
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            records = json.loads(result.stdout.decode())
            self.assertEqual(len(records), len(shard))
            concatenated.extend(records)

        one_shot = json.loads(run_cli(["json-array"], json.dumps(cases)).stdout.decode())
        for index, (shard_record, one_record) in enumerate(zip(concatenated, one_shot)):
            for field in ("ok", "family", "canonical", "identity_key_hex",
                          "identity_status", "parse_error"):
                self.assertEqual(shard_record[field], one_record[field],
                                 f"field {field} mismatch at {index}")

    def test_canonical_line_mode(self) -> None:
        payload = "2001:0db8::1\n::ffff:192.0.2.1\n192.168.001.1\n"
        result = run_cli(["--format", "canonical"], payload)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(
            result.stdout.decode().splitlines(),
            ["2001:db8::1", "::ffff:192.0.2.1", ""],
        )


if __name__ == "__main__":
    unittest.main()
