#!/usr/bin/env python3
"""End-to-end CLI protocol and required diagnostic-field contract."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "dlc"
ARTIFACTS = ROOT / "artifacts"

REQUIRED_RECORD_FIELDS = [
    "label_index",
    "item_index",
    "status",
    "empty_input",
    "input",
    "ascii_text",
    "original_codepoints",
    "consumed_range",
    "illegal_position",
    "roundtrip_verified",
    "canonical_ascii_text",
    "error",
]


def run(args: list[str], data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [str(CLI), *args],
        input=data,
        capture_output=True,
        check=False,
        timeout=60,
    )


def check(name: str, passed: bool, detail: str = "") -> dict:
    detail_text = detail if isinstance(detail, str) else json.dumps(
        detail, ensure_ascii=False)
    entry = {"name": name, "passed": bool(passed), "detail": detail_text[:1000]}
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    if not passed:
        raise AssertionError(f"{name}: {detail}")
    return entry


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    checks: list[dict] = []

    help_result = run(["--help"])
    checks.append(check(
        "help",
        help_result.returncode == 0 and b"Usage:" in help_result.stdout,
        help_result.stdout.decode("utf-8", "replace").splitlines()[0],
    ))

    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        temporary_path = Path(temporary)
        input_path = temporary_path / "labels.txt"
        output_path = temporary_path / "report.json"
        input_path.write_text("中国\nAé\n", encoding="utf-8")

        result = run([
            "encode", "--input", str(input_path), "--output", str(output_path),
            "--mode", "labels", "--policy", "identity", "--format", "json",
        ])
        checks.append(check("file-input-output", result.returncode == 0,
                             result.stderr.decode("utf-8", "replace")))
        report = json.loads(output_path.read_text(encoding="utf-8"))
        records = report["records"]
        checks.append(check("two-file-records", len(records) == 2,
                            f"count={len(records)}"))
        for record in records:
            missing = [field for field in REQUIRED_RECORD_FIELDS
                       if field not in record]
            checks.append(check(
                f"required-fields-{record['label_index']}",
                not missing, f"missing={missing}",
            ))
            checks.append(check(
                f"known-vector-{record['label_index']}",
                record["ascii_text"] in {"xn--fiqs8s", "xn--A-bga"}
                and record["roundtrip_verified"] is True
                and record["illegal_position"] is None,
                record["ascii_text"],
            ))

    jsonl_result = run([
        "decode", "--mode", "labels", "--policy", "identity", "--format", "jsonl",
    ], b"xn--fiqs8s\nxn--A-bga\n")
    jsonl_records = [json.loads(line) for line in jsonl_result.stdout.splitlines()]
    checks.append(check("jsonl-decode", jsonl_result.returncode == 0
                        and len(jsonl_records) == 2,
                        jsonl_result.stderr.decode("utf-8", "replace")))
    restored = ["".join(chr(cp) for cp in record["original_codepoints"])
                for record in jsonl_records]
    checks.append(check("jsonl-restore", restored == ["中国", "Aé"], str(restored)))

    boundary_63 = b"a" * 63 + b"\n"
    boundary_64 = b"a" * 64 + b"\n"
    valid_63 = run(["encode", "--policy", "dns", "--format", "jsonl"], boundary_63)
    invalid_64 = run(["encode", "--policy", "dns", "--format", "jsonl"], boundary_64)
    record_63 = json.loads(valid_63.stdout)
    record_64 = json.loads(invalid_64.stdout)
    checks.append(check("dns-63-valid", valid_63.returncode == 0
                        and record_63["status"] == "valid",
                        f"rc={valid_63.returncode}"))
    checks.append(check("dns-64-exposed", invalid_64.returncode == 2
                        and record_64["status"] == "invalid"
                        and record_64["error"]["code"] == "dlc_too_long",
                        record_64["error"]))

    unknown = run(["encode", "--bogus"])
    checks.append(check("unknown-option-rejected", unknown.returncode == 1,
                        unknown.stderr.decode("utf-8", "replace").splitlines()[-1]))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tool": "domain-label-codec.cli-contract",
        "passed": all(entry["passed"] for entry in checks),
        "checks": checks,
    }
    (ARTIFACTS / "cli-contract-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"CLI contract passed: {len(checks)} checks", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
