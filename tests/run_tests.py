"""Correctness suite: fused C output vs the Decimal high-precision oracle."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plb_io import MAGIC, lengths_close, reference_stats, truncate, write_plb

ROOT = Path(__file__).resolve().parent.parent
POLYSTAT = ROOT / "build" / "polystat"

INF = float("inf")
NAN = float("nan")


def run_cli(directory, text=False):
    cmd = [str(POLYSTAT)]
    if text:
        cmd.append("--text")
    cmd.append(str(directory))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc


def expected_doc(blocks_per_file):
    polylines = []
    aggregate_segments = 0
    aggregate_invalid = 0
    aggregate_length = 0.0
    non_finite_tails = 0
    for blocks in blocks_per_file:
        for poly_id, points in blocks:
            ref = reference_stats(points)
            ref = {"id": poly_id, **ref}
            polylines.append(ref)
            aggregate_segments += ref["valid_segments"]
            aggregate_invalid += ref["invalid_points"]
            aggregate_length += ref["total_length"]
            if ref["tail"] == "non_finite":
                non_finite_tails += 1
    return {
        "polylines": polylines,
        "batch_files": len(blocks_per_file),
        "polyline_count": len(polylines),
        "total_length_aggregate": aggregate_length,
        "valid_segments": aggregate_segments,
        "invalid_points": aggregate_invalid,
        "non_finite_tails": non_finite_tails,
    }


def assert_record_matches(case_name, got, want):
    for key in ("id", "point_count", "valid_segments", "invalid_points",
                "first_invalid", "last_invalid", "tail"):
        assert got[key] == want[key], (
            f"{case_name}: field {key}: got {got[key]} want {want[key]}")
    assert lengths_close(got["total_length"], want["total_length"]), (
        f"{case_name}: length got {got['total_length']!r} "
        f"want {want['total_length']!r}")


CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


@case("empty_directory")
def t_empty(tmp):
    d = tmp / "empty"
    d.mkdir()
    proc = run_cli(d)
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    assert doc["batch_files"] == 0
    assert doc["polyline_count"] == 0
    assert doc["polylines"] == []
    assert doc["total_length_aggregate"] == 0.0
    assert doc["valid_segments"] == 0
    assert doc["invalid_points"] == 0
    assert doc["non_finite_tails"] == 0


@case("empty_polyline")
def t_empty_line(tmp):
    return [[(1, [])]]


@case("single_point")
def t_single(tmp):
    return [[(2, [(3.0, 4.0)])]]


@case("duplicate_points_keep_zero_segments")
def t_duplicates(tmp):
    return [[(3, [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (2.0, 1.0)])]]


@case("non_finite_keeps_far_segments")
def t_nonfinite(tmp):
    # Segments 0-1 and 2-3 are finite; the bad point must not delete them
    # and must not be treated as zero.
    return [[(4, [(0.0, 0.0), (3.0, 4.0), (NAN, 1.0),
                  (NAN, INF), (10.0, 10.0), (13.0, 14.0)])]]


@case("huge_coordinates")
def t_huge(tmp):
    big = 1e300
    return [[(5, [(0.0, 0.0), (big, 0.0), (big, big), (-big, -big),
                  (1.0, 1.0)])]]


@case("infinities_and_signed_nan_payloads")
def t_inf(tmp):
    nan2 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    return [[(6, [(-INF, 0.0), (INF, -INF), (nan2, 5.0), (0.0, 0.0)])]]


@case("consecutive_batches_no_cross_accumulation")
def t_batches(tmp):
    long_line = (7, [(float(i), float(i) * 2.0) for i in range(1000)])
    # Same id in the next batch; single point must report length 0.
    single = (7, [(99.0, -99.0)])
    empty = (8, [])
    write_plb(tmp / "batch_00.plb", [long_line])
    write_plb(tmp / "batch_01.plb", [single, empty])
    return [[long_line], [single, empty]]


@case("tail_statuses")
def t_tails(tmp):
    return [[
        (10, []),
        (11, [(1.0, 1.0)]),
        (12, [(1.0, 1.0), (2.0, NAN)]),
        (13, [(NAN, 1.0), (2.0, 2.0)]),
    ]]


@case("mixed_bad_ranges")
def t_ranges(tmp):
    return [[(14, [(0.0, 0.0), (1.0, 1.0), (INF, 0.0),
                   (2.0, 2.0), (3.0, NAN), (4.0, 4.0), (NAN, NAN)])]]


def data_driven_case(name, blocks_per_file, tmp):
    for idx, blocks in enumerate(blocks_per_file):
        write_plb(tmp / f"batch_{idx:02d}.plb", blocks)
    proc = run_cli(tmp)
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    want = expected_doc(blocks_per_file)

    assert len(doc["polylines"]) == len(want["polylines"]), name
    for got, exp in zip(doc["polylines"], want["polylines"]):
        assert_record_matches(name, got, exp)
    for key in ("batch_files", "polyline_count", "valid_segments",
                "invalid_points", "non_finite_tails"):
        assert doc[key] == want[key], f"{name}: {key}"
    assert lengths_close(doc["total_length_aggregate"],
                         want["total_length_aggregate"]), name

    # Text mode must also run and carry the same per-line identity.
    text_proc = run_cli(tmp, text=True)
    assert text_proc.returncode == 0, text_proc.stderr
    for exp in want["polylines"]:
        assert f"polyline {exp['id']}:" in text_proc.stdout, name


@case("truncated_file_fails")
def t_truncated(tmp):
    write_plb(tmp / "ok.plb", [(1, [(0.0, 0.0), (1.0, 1.0)])])
    write_plb(tmp / "broken.plb", [(2, [(0.0, 0.0), (1.0, 1.0)])])
    truncate(tmp / "broken.plb",
             len(MAGIC) + 16 + 8)  # header + one point, second missing
    proc = run_cli(tmp)
    assert proc.returncode != 0


@case("bad_magic_fails")
def t_bad_magic(tmp):
    write_plb(tmp / "x.plb", [(1, [])])
    path = tmp / "x.plb"
    data = path.read_bytes()
    path.write_bytes(b"NOPE!!!" + data[8:])
    proc = run_cli(tmp)
    assert proc.returncode != 0


@case("non_plb_files_ignored")
def t_ignored(tmp):
    work = tmp / "work"
    work.mkdir()
    write_plb(work / "data.plb", [(1, [(0.0, 0.0), (3.0, 4.0)])])
    (work / "notes.txt").write_text("not a batch")
    proc = run_cli(work)
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    assert doc["batch_files"] == 1
    assert doc["polyline_count"] == 1
    assert_record_matches(
        "non_plb_files_ignored", doc["polylines"][0],
        {"id": 1, **reference_stats([(0.0, 0.0), (3.0, 4.0)])})


def main():
    if not POLYSTAT.exists():
        print("build/polystat missing; run `make`", file=sys.stderr)
        return 2

    failures = 0
    for name, fn in CASES:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            try:
                result = fn(tmp)
                if result is not None:
                    data_driven_case(name, result, tmp)
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
            except Exception as exc:  # pragma: no cover
                failures += 1
                print(f"ERROR {name}: {type(exc).__name__}: {exc}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
