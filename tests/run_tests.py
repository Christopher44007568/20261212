#!/usr/bin/env python3
"""Compare the C streaming parser against the full-file Python reference."""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIX = os.path.join(HERE, "fixtures")
ICODUMP = os.path.join(ROOT, "icodump")

sys.path.insert(0, HERE)
import gen_fixtures  # noqa: E402
import reference  # noqa: E402


def run_c(path):
    proc = subprocess.run([ICODUMP, path], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("icodump failed on %s: %s" % (path, proc.stderr))
    return proc.stdout


def run_ref(path):
    with open(path, "rb") as f:
        data = f.read()
    return "".join(reference.dump(o) + "\n" for o in reference.parse(data))


def check_semantics(path, lines):
    """Cross-checks that must hold regardless of the reference text."""
    problems = []
    header = json.loads(lines[0])
    entries = [json.loads(x) for x in lines[1:-1]]
    summary = json.loads(lines[-1])
    if summary["entries_reported"] != len(entries):
        problems.append("entry count mismatch with summary")
    if len(entries) != header["entry_count"]:
        problems.append("entry count mismatch with header")
    for i, e in enumerate(entries):
        if e["index"] != i:
            problems.append("entry order broken at %d" % i)
        if e["data"]["end"] != e["data"]["offset"] + e["data"]["size"]:
            problems.append("range end inconsistent at entry %d" % i)
        if header["file_type"] == "cur":
            if "hotspot" not in e:
                problems.append("CUR entry %d missing hotspot" % i)
            if "planes" in e or "dir_bit_count" in e:
                problems.append("CUR entry %d carries ICO-only state" % i)
        else:
            if "hotspot" in e:
                problems.append("ICO entry %d carries CUR hotspot" % i)
            if "planes" not in e or "dir_bit_count" not in e:
                problems.append("ICO entry %d missing planes/bit count" % i)
    return problems


def main():
    gen_fixtures.main()
    names = sorted(os.listdir(FIX))
    failures = 0
    for name in names:
        path = os.path.join(FIX, name)
        c_out = run_c(path)
        ref_out = run_ref(path)
        problems = []
        if c_out != ref_out:
            c_lines = c_out.splitlines()
            r_lines = ref_out.splitlines()
            for i, (a, b) in enumerate(zip(c_lines, r_lines)):
                if a != b:
                    problems.append(
                        "line %d differs:\n  C:   %s\n  ref: %s" % (i, a, b))
                    break
            if len(c_lines) != len(r_lines):
                problems.append("line count differs: C=%d ref=%d"
                                % (len(c_lines), len(r_lines)))
        problems += check_semantics(path, c_out.splitlines())
        if problems:
            failures += 1
            print("FAIL %s" % name)
            for p in problems:
                print("  " + p.replace("\n", "\n  "))
        else:
            print("PASS %s" % name)

    # Duplicate sizes must survive: ok_bmp_dup.ico has two 32x32 entries.
    dup = subprocess.run([ICODUMP, os.path.join(FIX, "ok_bmp_dup.ico")],
                         capture_output=True, text=True).stdout.splitlines()
    sizes = [json.loads(x)["width"] for x in dup if '"entry"' in x]
    if sizes != [32, 32, 16]:
        failures += 1
        print("FAIL duplicate sizes were reordered or dropped: %s" % sizes)
    else:
        print("PASS duplicate-size preservation")

    # Per-file parser state must stay below 128 KiB.
    state = int(subprocess.run([ICODUMP, "--state-size"],
                               capture_output=True, text=True).stdout)
    if state >= 128 * 1024:
        failures += 1
        print("FAIL parser state %d bytes >= 128 KiB" % state)
    else:
        print("PASS parser state %d bytes < 128 KiB" % state)

    print("---")
    if failures:
        print("%d failure(s)" % failures)
        return 1
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
