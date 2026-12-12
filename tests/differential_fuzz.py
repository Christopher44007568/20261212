#!/usr/bin/env python3
"""Differential tests for the C++ address normalizer.

The oracle is Go's ``net/netip`` package, which defines the strict parser and
RFC 5952-style canonical text used by this project.  The script also checks
line/JSON-array entry points, empty batches, sharded consecutive batches and
duplicate inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "addrnorm"
GO_ORACLE = ROOT / "build" / "go_reference"
REPORT = ROOT / "reports" / "differential-report.json"

CURATED = [
    "",
    "127.0.0.1",
    "0.0.0.0",
    "255.255.255.255",
    "192.168.1.1",
    "192.168.001.1",
    "0177.0.0.1",
    "0x7f.0.0.1",
    "192.168.1.256",
    "192.168.1",
    "192.168..1",
    " 1.2.3.4 ",
    "1.2.3.4\n",
    "1.2.3.4.",
    "1.2.3",
    "1",
    "2001:db8:0:0:0:0:0:1",
    "2001:db8::1",
    "2001:db8::",
    "::",
    "0:0:0:0:0:0:0:1",
    "1:2:3:4:5:6:7:8",
    "1:2:3:4:5:6:7:8:9",
    "1::2:3:4:5:6:7:8",
    "1::2::3",
    ":::1",
    "1:::2",
    "2001:db8::10000",
    "2001:db8::gggg",
    "2001:DB8::ABCD",
    "2001:0db8:0000:0000:0000:0000:0000:0001",
    "1:0:0:0:0:0:0:1",
    "1:0:0:0:0:0:1:0",
    "1:0:0:0:0:1:0:0",
    "0:0:1:0:0:0:0:1",
    "0:0:0:1:0:0:0:1",
    "1:1:0:0:0:0:0:1",
    "0:0:0:0:0:0:1:1",
    "2001:db8:0:0:1:0:0:1",
    "::ffff:192.0.2.1",
    "::ffff:c000:201",
    "::FFFF:192.0.2.1",
    "0:0:0:0:0:ffff:192.0.2.1",
    "::ffff:0:0",
    "::ffff:0.0.0.0",
    "0:0:0:0:0:ffff:0:0",
    "::ffff:255.255.255.255",
    "::192.0.2.1",
    "2001:db8::192.0.2.1",
    "::ffff:0:192.0.2.1",
    "::ffff:192.0.2.256",
    "::ffff:1.2.3",
    "::ffff:1.2.3.4.5",
    "::ffff:001.2.3.4",
    "fe80::1%eth0",
    "fe80::1%ETH0",
    "fe80::1%9th0",
    "fe80::1%e t0",
    "fe80::1%et:0",
    "fe80::1%F.th0",
    "fe80::1%et.0",
    "fe80::%eeth0",
    "fe80::1%",
    "fe80::1%eth%0",
    "::ffff:192.0.2.1%eth0",
    "fe80::1%eth0/64",
    "192.0.2.1/24",
    "2001:db8::/32",
    "::ffff:192.0.2.1:80",
    "2001:db8::1%",
    "2001:db8::1%eth0%x",
    "%eth0",
    "::%eth0",
    "[::1]:80",
]


def run_command(command: list[str], input_bytes: bytes) -> bytes:
    process = subprocess.run(
        command,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"command failed ({process.returncode}): {' '.join(command)}\n"
            f"stderr: {process.stderr.decode('utf-8', 'replace')[:2000]}"
        )
    return process.stdout


def build_go_oracle() -> None:
    if GO_ORACLE.exists():
        return
    GO_ORACLE.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        ["go", "build", "-o", str(GO_ORACLE), str(ROOT / "tests" / "go_reference.go")],
        b"",
    )


def cxx_array(cases: list[str]) -> list[dict[str, Any]]:
    payload = json.dumps(cases, ensure_ascii=False).encode("utf-8")
    output = run_command([str(CLI), "json-array"], payload)
    return json.loads(output.decode("utf-8"))


def go_array(cases: list[str]) -> list[dict[str, Any]]:
    payload = json.dumps(cases, ensure_ascii=False).encode("utf-8")
    output = run_command([str(GO_ORACLE)], payload)
    return json.loads(output.decode("utf-8"))


def random_cases(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    cases: list[str] = []

    def ipv4() -> str:
        parts = [str(rng.randrange(256)) for _ in range(4)]
        choice = rng.randrange(8)
        if choice == 0:
            parts[rng.randrange(4)] = "0" + parts[rng.randrange(4)]
        elif choice == 1:
            parts[rng.randrange(4)] = str(rng.randrange(256, 300))
        elif choice == 2:
            parts = parts[: rng.randrange(1, 4)]
        elif choice == 3:
            parts.append(str(rng.randrange(256)))
        elif choice == 4:
            parts[rng.randrange(4)] = "0x" + format(rng.randrange(256), "x")
        return ".".join(parts)

    def ipv6_group() -> str:
        value = rng.randrange(1 << 16)
        style = rng.randrange(4)
        if style == 0:
            return format(value, "x")
        if style == 1:
            return format(value, "X")
        if style == 2:
            return format(value, "04x")
        return format(value, "04X")

    def ipv6() -> str:
        groups = [rng.randrange(1 << 16) for _ in range(8)]
        choice = rng.randrange(10)
        if choice < 4:
            return ":".join(ipv6_group() for _ in groups)
        if choice < 7:
            start = rng.randrange(7)
            max_length = min(5, 8 - start)
            length = rng.randrange(2, max_length + 1)
            compressed = groups[:start] + [0] * length + groups[start + length :]
            left = ":".join(format(group, "x") for group in compressed[:start])
            right = ":".join(format(group, "x") for group in compressed[start + length :])
            return f"{left}::{right}" if left and right else f"{left}{'::' if left else '::'}{right}"
        if choice == 7:
            octets = [rng.randrange(256) for _ in range(4)]
            prefix = ":".join(ipv6_group() for _ in range(6))
            return prefix + ":" + ".".join(map(str, octets))
        if choice == 8:
            return "::" + ":".join(ipv6_group() for _ in range(rng.randrange(1, 8)))
        return "::"

    def mapped() -> str:
        octets = [rng.randrange(256) for _ in range(4)]
        choice = rng.randrange(5)
        dotted = ".".join(map(str, octets))
        hexed = [
            format((octets[0] << 8) | octets[1], "x"),
            format((octets[2] << 8) | octets[3], "x"),
        ]
        if choice == 0:
            return "::ffff:" + dotted
        if choice == 1:
            return "::ffff:" + ":".join(hexed)
        if choice == 2:
            return "0:0:0:0:0:ffff:" + ":".join(hexed)
        if choice == 3:
            return "::FFFF:" + ":".join(h.upper().zfill(4) for h in hexed)
        return "::ffff:" + dotted + "%" + rng.choice(["eth0", "eth1", "9", "en0"])

    generators = [ipv4, ipv6, mapped, ipv6, ipv4]
    for _ in range(count):
        kind = rng.randrange(len(generators) + 2)
        if kind < len(generators):
            cases.append(generators[kind]())
        elif kind == len(generators):
            cases.append(rng.choice(CURATED))
        else:
            cases.append(rng.choice(["", "bad", "1.2.3.256", "1::2::3", ":::1", "zzzz::1"]))

    # Explicit duplicates exercise identity equality and batch replay.
    for value in ["192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1"]:
        cases.extend([value, value, value])
    rng.shuffle(cases)
    return cases


def compare_one(index: int, cxx: dict[str, Any], go: dict[str, Any]) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    if bool(cxx.get("ok")) != bool(go.get("ok")):
        mismatches.append({"index": index, "field": "ok", "cxx": cxx, "go": go})
        return mismatches
    if not cxx.get("ok"):
        return mismatches
    if cxx.get("family") != go.get("family"):
        mismatches.append({
            "index": index, "field": "family",
            "cxx_family": cxx.get("family"), "go_family": go.get("family"),
            "input": go.get("input"),
        })
    if cxx.get("canonical") != go.get("canonical"):
        mismatches.append({
            "index": index, "field": "canonical",
            "input": go.get("input"),
            "cxx": cxx.get("canonical"), "go": go.get("canonical"),
        })
    cxx_zone = cxx.get("zone") or ""
    go_zone = go.get("zone") or ""
    if cxx_zone != go_zone:
        mismatches.append({
            "index": index, "field": "zone",
            "input": go.get("input"),
            "cxx": cxx.get("zone"), "go": go_zone,
        })
    return mismatches


def check_batches(cases: list[str]) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    boundaries = [0, 1, 2, 3, 7, 16, 64, 257, len(cases)]
    start = 0
    for end in boundaries:
        if end <= start:
            continue
        batch = cases[start:end]
        cxx_records = cxx_array(batch)
        go_records = go_array(batch)
        if len(cxx_records) != len(batch):
            mismatches.append({"batch": [start, end], "error": "record count mismatch"})
        for offset, (cxx_record, go_record) in enumerate(zip(cxx_records, go_records)):
            for mismatch in compare_one(start + offset, cxx_record, go_record):
                mismatch["batch_range"] = [start, end]
                mismatches.append(mismatch)
        start = end
    return mismatches


def check_line_entry(cases: list[str]) -> list[dict[str, Any]]:
    line_cases = [case for case in cases if "\n" not in case and "\r" not in case]
    payload = ("\n".join(line_cases) + "\n").encode("utf-8")
    output = run_command([str(CLI), "--format", "jsonl"], payload)
    records = [json.loads(line) for line in output.decode("utf-8").splitlines() if line]
    array_records = cxx_array(line_cases)
    mismatches = []
    if len(records) != len(line_cases):
        mismatches.append({"error": "jsonl record count", "expected": len(line_cases), "actual": len(records)})
    for index, (line_record, array_record) in enumerate(zip(records, array_records)):
        if line_record != array_record:
            mismatches.append({"index": index, "line": line_record, "array": array_record})
    return mismatches


def check_fast_canonical(cases: list[str]) -> list[dict[str, Any]]:
    """Check the optimized canonical line path against the Go oracle."""
    line_cases = [case for case in cases if "\n" not in case and "\r" not in case]
    payload = ("\n".join(line_cases) + "\n").encode("utf-8")
    output = run_command([str(CLI), "--format", "canonical"], payload)
    lines = output.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    expectations = go_array(line_cases)
    mismatches: list[dict[str, Any]] = []
    if len(lines) != len(line_cases):
        mismatches.append({
            "error": "fast canonical line count",
            "expected": len(line_cases),
            "actual": len(lines),
        })
    for index, (case, expectation, line) in enumerate(zip(line_cases, expectations, lines)):
        if expectation.get("ok"):
            if line != expectation.get("canonical"):
                mismatches.append({
                    "index": index,
                    "input": case,
                    "fast": line,
                    "go": expectation.get("canonical"),
                    "field": "fast_canonical",
                })
        elif line != "":
            mismatches.append({
                "index": index,
                "input": case,
                "fast": line,
                "go": None,
                "field": "fast_invalid_empty",
            })
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()

    if not CLI.exists():
        print(f"missing {CLI}; run make first", file=sys.stderr)
        return 2
    build_go_oracle()
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)

    cases = CURATED + random_cases(args.count, args.seed)
    cxx_records = cxx_array(cases)
    go_records = go_array(cases)

    mismatches: list[dict[str, Any]] = []
    for index, (cxx_record, go_record) in enumerate(zip(cxx_records, go_records)):
        mismatches.extend(compare_one(index, cxx_record, go_record))

    mismatches.extend(check_batches(cases))
    mismatches.extend(check_line_entry(cases))
    mismatches.extend(check_fast_canonical(cases))

    duplicate_identity_groups: dict[str, list[int]] = {}
    for index, record in enumerate(cxx_records):
        if record.get("ok"):
            key = record["identity_key_hex"]
            duplicate_identity_groups.setdefault(key, []).append(index)
    duplicate_groups = {key: indexes for key, indexes in duplicate_identity_groups.items()
                        if len(indexes) > 1}

    report = {
        "schema": "addrnorm-differential/1.0",
        "case_count": len(cases),
        "random_count": args.count,
        "seed": args.seed,
        "mismatch_count": len(mismatches),
        "duplicate_identity_groups": len(duplicate_groups),
        "mismatches": mismatches[:100],
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")

    print(f"differential cases={len(cases)} mismatches={len(mismatches)} "
          f"duplicate_groups={len(duplicate_groups)}")
    if mismatches:
        for mismatch in mismatches[:20]:
            print(json.dumps(mismatch, ensure_ascii=False)[:2000])
        return 1
    print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
