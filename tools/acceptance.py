#!/usr/bin/env python3
"""Independent end-to-end acceptance checks for bc1guard.

This script uses only the Python standard library.  It contains a separate
direct BC1 oracle, generates the adversarial cases named by the task, invokes
the compiled CLI, and compares every emitted artifact and audit fact.
"""

from __future__ import annotations

import json
import platform
import random
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CLI = BUILD / "bc1guard"
ARTIFACT_ROOT = ROOT / "artifacts"
CASE_ROOT = ARTIFACT_ROOT / "acceptance"
BENCH_REPORT = ARTIFACT_ROOT / "benchmark-report.json"
MEMORY_REPORT = ARTIFACT_ROOT / "memory-report.json"
REPORT_PATH = ARTIFACT_ROOT / "acceptance-report.json"

CHECKS: list[dict] = []
CASE_SUMMARIES: list[dict] = []


def check(name: str, passed: bool, detail: object = None) -> bool:
    record = {"name": name, "passed": bool(passed)}
    if detail is not None:
        record["detail"] = detail
    CHECKS.append(record)
    if not passed:
        print(f"[FAIL] {name}: {detail}", file=sys.stderr)
    return bool(passed)


def run_command(command: list[str], *, expect_success: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if expect_success and result.returncode != 0:
        raise AssertionError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def expand5(value: int) -> int:
    return ((value << 3) | (value >> 2)) & 0xFF


def expand6(value: int) -> int:
    return ((value << 2) | (value >> 4)) & 0xFF


def bc1_palette(c0: int, c1: int) -> list[tuple[int, int, int, int]]:
    r0 = expand5((c0 >> 11) & 0x1F)
    g0 = expand6((c0 >> 5) & 0x3F)
    b0 = expand5(c0 & 0x1F)
    r1 = expand5((c1 >> 11) & 0x1F)
    g1 = expand6((c1 >> 5) & 0x3F)
    b1 = expand5(c1 & 0x1F)

    palette = [
        (r0, g0, b0, 255),
        (r1, g1, b1, 255),
    ]
    if c0 > c1:
        palette.append((
            (2 * r0 + r1) // 3,
            (2 * g0 + g1) // 3,
            (2 * b0 + b1) // 3,
            255,
        ))
        palette.append((
            (r0 + 2 * r1) // 3,
            (g0 + 2 * g1) // 3,
            (b0 + 2 * b1) // 3,
            255,
        ))
    else:
        palette.append(((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255))
        palette.append((0, 0, 0, 0))
    return palette


def make_block(c0: int, c1: int, row_bytes: list[int] | None = None,
               constant_index: int | None = None) -> bytes:
    if row_bytes is None:
        if constant_index is None:
            row_bytes = [0, 0, 0, 0]
        else:
            byte = 0
            for x in range(4):
                byte |= (constant_index & 3) << (2 * x)
            row_bytes = [byte] * 4
    if len(row_bytes) != 4 or any(not 0 <= value <= 255 for value in row_bytes):
        raise ValueError("invalid BC1 index row bytes")
    return struct.pack("<HH4B", c0 & 0xFFFF, c1 & 0xFFFF, *row_bytes)


def oracle_decode(data: bytes, width: int, height: int) -> dict:
    if width == 0 or height == 0:
        block_columns = 0
        block_rows = 0
    else:
        block_columns = (width + 3) // 4
        block_rows = (height + 3) // 4
    block_count = block_columns * block_rows
    expected_input = block_count * 8

    rgba = bytearray(width * height * 4)
    transparency = bytearray(width * height)
    block_ids = [0] * (width * height)
    blocks: list[dict] = []
    tails: list[dict] = []

    if len(data) != expected_input:
        return {"length_ok": False, "expected_input": expected_input}

    for block_y in range(block_rows):
        for block_x in range(block_columns):
            block_id = block_y * block_columns + block_x
            source_offset = block_id * 8
            block = data[source_offset:source_offset + 8]
            c0 = struct.unpack_from("<H", block, 0)[0]
            c1 = struct.unpack_from("<H", block, 2)[0]
            palette = bc1_palette(c0, c1)

            origin_x = block_x * 4
            origin_y = block_y * 4
            valid_width = min(4, width - origin_x) if width else 0
            valid_height = min(4, height - origin_y) if height else 0
            rows = []
            written_pixels = 0
            output_byte_count = 0

            for row_in_block in range(valid_height):
                y = origin_y + row_in_block
                row_byte = block[4 + row_in_block]
                x_begin = origin_x
                x_end = origin_x + valid_width
                output_offset = (y * width + origin_x) * 4
                byte_count = valid_width * 4
                rows.append({
                    "y": y,
                    "x_begin": x_begin,
                    "x_end": x_end,
                    "output_offset": output_offset,
                    "byte_count": byte_count,
                })
                output_byte_count += byte_count

                for x_in_block in range(valid_width):
                    x = origin_x + x_in_block
                    index = (row_byte >> (2 * x_in_block)) & 3
                    color = palette[index]
                    pixel_index = y * width + x
                    offset = pixel_index * 4
                    rgba[offset:offset + 4] = bytes(color)
                    transparency[pixel_index] = 1 if color[3] == 0 else 0
                    block_ids[pixel_index] = block_id
                    written_pixels += 1

            block_record = {
                "block_id": block_id,
                "block_x": block_x,
                "block_y": block_y,
                "source_offset": source_offset,
                "endpoint0": f"0x{c0:04x}",
                "endpoint1": f"0x{c1:04x}",
                "transparent_mode": c0 <= c1,
                "palette_rgba": [list(color) for color in palette],
                "write": {
                    "destination_x": origin_x,
                    "destination_y": origin_y,
                    "valid_width": valid_width,
                    "valid_height": valid_height,
                    "written_pixels": written_pixels,
                    "output_byte_count": output_byte_count,
                    "rows": rows,
                },
            }
            blocks.append(block_record)

            if valid_width < 4 or valid_height < 4:
                tails.append({
                    "block_id": block_id,
                    "block_x": block_x,
                    "block_y": block_y,
                    "valid_width": valid_width,
                    "valid_height": valid_height,
                    "missing_columns": 4 - valid_width,
                    "missing_rows": 4 - valid_height,
                    "written_pixels": valid_width * valid_height,
                    "outside_padded_pixels": 16 - valid_width * valid_height,
                    "right_edge": valid_width < 4,
                    "bottom_edge": valid_height < 4,
                })

    return {
        "length_ok": True,
        "expected_input": expected_input,
        "block_columns": block_columns,
        "block_rows": block_rows,
        "block_count": block_count,
        "rgba": bytes(rgba),
        "transparency": bytes(transparency),
        "block_ids": block_ids,
        "blocks": blocks,
        "tails": tails,
        "extent": {
            "x0": 0,
            "y0": 0,
            "x1": width,
            "y1": height,
            "pixel_count": width * height,
            "byte_count": width * height * 4,
        },
    }


def first_byte_difference(actual: bytes, expected: bytes) -> int | None:
    for index, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return index
    if len(actual) != len(expected):
        return min(len(actual), len(expected))
    return None


def run_raw_case(case: dict, case_dir: Path) -> bool:
    name = case["name"]
    width = case["width"]
    height = case["height"]
    data = case["data"]
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "input.bc1"
    rgba_path = case_dir / "output.rgba"
    class_path = case_dir / "output.class.u8"
    ids_path = case_dir / "output.blockids.u32"
    audit_path = case_dir / "audit.json"
    input_path.write_bytes(data)

    command = [
        str(CLI), "decode",
        "--width", str(width),
        "--height", str(height),
        "--input", str(input_path),
        "--output", str(rgba_path),
        "--class-output", str(class_path),
        "--block-id-output", str(ids_path),
        "--audit-output", str(audit_path),
    ]
    result = run_command(command, expect_success=False)
    if not check(f"{name}:cli_exit_zero", result.returncode == 0,
                 {"returncode": result.returncode, "stderr": result.stderr[-2000:]}):
        CASE_SUMMARIES.append({"name": name, "passed": False})
        return False

    expected = oracle_decode(data, width, height)
    if not check(f"{name}:oracle_input_length", expected["length_ok"]):
        return False

    actual_rgba = rgba_path.read_bytes()
    actual_class = class_path.read_bytes()
    actual_ids_bytes = ids_path.read_bytes()
    audit = json.loads(audit_path.read_text())

    mismatch = first_byte_difference(actual_rgba, expected["rgba"])
    check(f"{name}:pixel_rgba_exact", mismatch is None,
          {"first_difference": mismatch,
           "actual_length": len(actual_rgba),
           "expected_length": len(expected["rgba"]),
           "sample_actual": actual_rgba[max(0, (mismatch or 0) - 4):(mismatch or 0) + 8].hex(),
           "sample_expected": expected["rgba"][max(0, (mismatch or 0) - 4):(mismatch or 0) + 8].hex()})
    check(f"{name}:transparency_class_exact", actual_class == expected["transparency"],
          {"actual_length": len(actual_class), "expected_length": len(expected["transparency"])})

    expected_ids = struct.pack(f"<{len(expected['block_ids'])}I", *expected["block_ids"])
    id_difference = first_byte_difference(actual_ids_bytes, expected_ids)
    check(f"{name}:block_identity_map_exact", actual_ids_bytes == expected_ids,
          {"first_difference": id_difference,
           "actual_bytes": len(actual_ids_bytes),
           "expected_bytes": len(expected_ids),
           "actual_prefix": actual_ids_bytes[:32].hex(),
           "expected_prefix": expected_ids[:32].hex()})

    metadata_checks = [
        ("status", audit.get("status") == "ok", audit.get("status")),
        ("width", audit.get("width") == width, audit.get("width")),
        ("height", audit.get("height") == height, audit.get("height")),
        ("block_columns", audit.get("block_columns") == expected["block_columns"], audit.get("block_columns")),
        ("block_rows", audit.get("block_rows") == expected["block_rows"], audit.get("block_rows")),
        ("block_count", audit.get("block_count") == expected["block_count"], audit.get("block_count")),
        ("expected_input_bytes", audit.get("expected_input_bytes") == expected["expected_input"], audit.get("expected_input_bytes")),
        ("consumed_input_bytes", audit.get("consumed_input_bytes") == expected["expected_input"], audit.get("consumed_input_bytes")),
        ("output_bytes", audit.get("output_bytes") == len(expected["rgba"]), audit.get("output_bytes")),
        ("write_extent", audit.get("actual_write_extent") == expected["extent"], audit.get("actual_write_extent")),
        ("block_records", audit.get("blocks") == expected["blocks"], f"{len(audit.get('blocks', []))} vs {len(expected['blocks'])}"),
        ("tail_states", audit.get("tail_blocks") == expected["tails"], f"{len(audit.get('tail_blocks', []))} vs {len(expected['tails'])}"),
    ]
    all_metadata = True
    for label, passed, detail in metadata_checks:
        if not check(f"{name}:{label}", passed, detail):
            all_metadata = False

    passed = mismatch is None and actual_class == expected["transparency"] and \
        actual_ids_bytes == expected_ids and all_metadata
    CASE_SUMMARIES.append({
        "name": name,
        "passed": passed,
        "width": width,
        "height": height,
        "blocks": expected["block_count"],
        "pixels": width * height,
        "tail_blocks": len(expected["tails"]),
    })
    return passed


def build_cases() -> list[dict]:
    rng = random.Random(20261212)
    cases: list[dict] = []

    cases.append({"name": "empty_0x0", "width": 0, "height": 0, "data": b""})
    cases.append({"name": "empty_width_zero", "width": 0, "height": 9, "data": b""})
    cases.append({"name": "single_1x1_extreme_opaque", "width": 1, "height": 1,
                  "data": make_block(0xFFFF, 0x0000, constant_index=0)})
    cases.append({"name": "all_transparent_equal_endpoints_3x3", "width": 3, "height": 3,
                  "data": make_block(0x0000, 0x0000, constant_index=3)})
    cases.append({"name": "transparent_selector_bright_c1_4x4", "width": 4, "height": 4,
                  "data": make_block(0x0000, 0xFFFF, constant_index=3)})

    edge_blocks = [
        make_block(0xF800, 0x0000, constant_index=0),
        make_block(0x07E0, 0x0000, constant_index=0),
        make_block(0x001F, 0x0000, constant_index=0),
        make_block(0xFFFF, 0x0000, constant_index=0),
    ]
    cases.append({"name": "edge_grid_5x5_block_identity", "width": 5, "height": 5,
                  "data": b"".join(edge_blocks)})

    duplicate_blocks = [
        make_block(0xF800, 0x0000, constant_index=0),
        make_block(0x07E0, 0x0000, constant_index=1),
        make_block(0x001F, 0x0000, constant_index=2),
        make_block(0xFFFF, 0x8000, constant_index=3),
    ]
    cases.append({"name": "duplicate_indices_all_selectors_8x8", "width": 8, "height": 8,
                  "data": b"".join(duplicate_blocks)})

    extreme_pairs = [(0x0000, 0xFFFF), (0xFFFF, 0x0000), (0x8410, 0x7BDE),
                     (0x0001, 0xFFFE), (0x7FFF, 0x8000), (0xF7FF, 0xF800),
                     (0xFFFE, 0x0001), (0x1234, 0x4321), (0x0000, 0x0000)]
    extreme_blocks = [
        make_block(c0, c1, row_bytes=[0x00, 0x55, 0xAA, 0xFF])
        for c0, c1 in extreme_pairs
    ]
    cases.append({"name": "extreme_colors_and_every_index_12x12", "width": 12, "height": 12,
                  "data": b"".join(extreme_blocks)})

    shapes = [
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 7), (1, 31),
        (2, 1), (3, 1), (4, 1), (5, 1), (7, 1), (31, 1),
        (2, 2), (2, 3), (3, 2), (3, 3), (5, 2), (2, 5),
        (6, 3), (3, 6), (7, 5), (5, 7), (9, 2), (2, 9),
        (13, 1), (1, 13), (13, 7), (7, 13), (17, 11), (11, 17),
        (31, 17), (17, 31), (33, 33), (63, 63),
    ]
    for width, height in shapes:
        columns = (width + 3) // 4
        rows = (height + 3) // 4
        blocks = []
        for _ in range(columns * rows):
            c0 = rng.randrange(1 << 16)
            c1 = rng.randrange(1 << 16)
            row_bytes = [rng.randrange(256) for _ in range(4)]
            blocks.append(make_block(c0, c1, row_bytes))
        cases.append({
            "name": f"random_tail_w{width}_h{height}",
            "width": width,
            "height": height,
            "data": b"".join(blocks),
        })
    return cases


def write_sequence(frames: list[tuple[int, int, bytes]], path: Path) -> None:
    sequence = bytearray(b"BC1SEQv1")
    sequence += struct.pack("<I", len(frames))
    for width, height, payload in frames:
        sequence += struct.pack("<IIQ", width, height, len(payload))
        sequence += payload
    path.write_bytes(sequence)


def check_sequence() -> bool:
    sequence_dir = CASE_ROOT / "sequence"
    sequence_dir.mkdir(parents=True, exist_ok=True)

    edge_data = b"".join([
        make_block(0xF800, 0x0000, constant_index=0),
        make_block(0x07E0, 0x0000, constant_index=0),
        make_block(0x001F, 0x0000, constant_index=0),
        make_block(0xFFFF, 0x0000, constant_index=0),
    ])
    transparent_data = make_block(0x0000, 0x0000, constant_index=3)
    random_data = b"".join([
        make_block(0x1234, 0x4321, [0x00, 0x55, 0xAA, 0xFF]),
        make_block(0xFFFF, 0x0000, [0xFF, 0xAA, 0x55, 0x00]),
        make_block(0x0000, 0xFFFF, [0x11, 0x22, 0x33, 0x44]),
        make_block(0x8410, 0x7BDE, [0x9E, 0x37, 0x7F, 0xC1]),
        make_block(0xABCD, 0xDCBA, [0x01, 0x82, 0x43, 0xC4]),
        make_block(0x5555, 0xAAAA, [0xFF, 0xFF, 0x00, 0x00]),
    ])
    frames = [(5, 5, edge_data), (3, 3, transparent_data), (11, 6, random_data)]
    sequence_path = sequence_dir / "consecutive.bc1seq"
    out_dir = sequence_dir / "frames"
    write_sequence(frames, sequence_path)

    result = run_command([
        str(CLI), "sequence", "--input", str(sequence_path), "--outdir", str(out_dir)
    ], expect_success=False)
    ok = check("sequence:cli_exit_zero", result.returncode == 0, result.stderr[-2000:])
    if result.returncode != 0:
        return False

    report_path = out_dir / "sequence-report.json"
    sequence_report = json.loads(report_path.read_text())
    check("sequence:frame_count", sequence_report.get("frame_count") == 3,
          sequence_report.get("frame_count"))

    for index, (width, height, payload) in enumerate(frames):
        expected = oracle_decode(payload, width, height)
        prefix = f"frame-{index:04d}"
        rgba = (out_dir / f"{prefix}.rgba").read_bytes()
        classes = (out_dir / f"{prefix}.class.u8").read_bytes()
        ids_bytes = (out_dir / f"{prefix}.blockids.u32").read_bytes()
        audit = json.loads((out_dir / f"{prefix}.audit.json").read_text())
        expected_ids = struct.pack(f"<{len(expected['block_ids'])}I", *expected["block_ids"])
        check(f"sequence:frame_{index}_rgba", rgba == expected["rgba"],
              first_byte_difference(rgba, expected["rgba"]))
        check(f"sequence:frame_{index}_classes", classes == expected["transparency"])
        check(f"sequence:frame_{index}_block_ids", ids_bytes == expected_ids)
        check(f"sequence:frame_{index}_audit",
              audit.get("status") == "ok"
              and audit.get("blocks") == expected["blocks"]
              and audit.get("tail_blocks") == expected["tails"]
              and audit.get("actual_write_extent") == expected["extent"])

    # Re-run the first frame through the raw CLI after later frames.  A shared
    # palette or mutable decoder state would make this differ from its oracle.
    replay_dir = sequence_dir / "replay"
    replay_dir.mkdir(exist_ok=True)
    input_path = replay_dir / "frame0.bc1"
    output_path = replay_dir / "frame0.rgba"
    input_path.write_bytes(edge_data)
    replay = run_command([
        str(CLI), "decode", "--width", "5", "--height", "5",
        "--input", str(input_path), "--output", str(output_path),
    ])
    expected_edge = oracle_decode(edge_data, 5, 5)
    check("sequence:replay_first_frame_after_other_palettes",
          output_path.read_bytes() == expected_edge["rgba"])
    return ok


def check_error_contract() -> None:
    error_dir = CASE_ROOT / "errors"
    error_dir.mkdir(parents=True, exist_ok=True)
    block = make_block(0xF800, 0x0000, constant_index=0)
    truncated = error_dir / "truncated.bc1"
    trailing = error_dir / "trailing.bc1"
    truncated.write_bytes(block[:7])
    trailing.write_bytes(block + b"\x00")

    for name, path, expected_status in [
        ("truncated_input", truncated, "input_too_short"),
        ("trailing_input", trailing, "input_too_long"),
    ]:
        result = run_command([
            str(CLI), "decode", "--width", "1", "--height", "1",
            "--input", str(path), "--output", str(error_dir / f"{name}.rgba"),
            "--audit-output", str(error_dir / f"{name}.json"),
        ], expect_success=False)
        check(f"error:{name}:nonzero_exit", result.returncode != 0, result.returncode)
        check(f"error:{name}:status", expected_status in result.stderr, result.stderr[-1000:])


def check_performance_and_memory() -> bool:
    if not CLI.exists():
        check("performance:cli_built", False, str(CLI))
        return False
    BENCH_REPORT.parent.mkdir(parents=True, exist_ok=True)
    bench = run_command([
        str(CLI), "bench", "--width", "4097", "--height", "4097",
        "--repeats", "7", "--json", str(BENCH_REPORT),
    ], expect_success=False)
    check("performance:bench_exit_zero", bench.returncode == 0, bench.stderr[-2000:])
    if BENCH_REPORT.exists():
        report = json.loads(BENCH_REPORT.read_text())
        speedup = float(report.get("speedup_median_ratio", 0.0))
        check("performance:speedup_at_least_7x", speedup >= 7.0,
              {"speedup_median_ratio": speedup,
               "fast_median_seconds": report.get("fast_median_seconds"),
               "baseline_median_seconds": report.get("baseline_elementwise_median_seconds")})
        check("performance:fast_correctness_checksum", report.get("correctness_passed") is True,
              {"fast": report.get("checksum_fast"), "baseline": report.get("checksum_baseline")})
    else:
        check("performance:report_exists", False)

    memory = run_command([
        str(CLI), "memory-probe", "--width", "4097", "--height", "4097",
        "--json", str(MEMORY_REPORT),
    ], expect_success=False)
    check("memory:probe_exit_zero", memory.returncode == 0, memory.stderr[-2000:])
    if MEMORY_REPORT.exists():
        report = json.loads(MEMORY_REPORT.read_text())
        ratio = float(report.get("raw_peak_runtime_aux_ratio", 1.0))
        check("memory:auxiliary_ratio_at_most_10_percent", ratio <= 0.10,
              {"raw_peak_runtime_aux_ratio": ratio,
               "decoder_heap_scratch_bytes": report.get("decoder_heap_scratch_bytes"),
               "peak_rss_kib": report.get("peak_rss_kib"),
               "output_bytes": report.get("output_bytes")})
        check("memory:no_decoder_heap_scratch",
              report.get("decoder_heap_scratch_bytes") == 0)
        check("memory:gate_passed", report.get("memory_gate_passed") is True)
    else:
        check("memory:report_exists", False)
    return True


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    CASE_ROOT.mkdir(parents=True, exist_ok=True)

    build = run_command(["make", "-C", str(ROOT), "all", "test"])
    check("build:make_all_and_test", build.returncode == 0,
          (build.stdout + build.stderr)[-4000:])
    if build.returncode != 0 or not CLI.exists():
        write_report(started, False)
        return 1

    cases = build_cases()
    case_results = []
    for case in cases:
        case_dir = CASE_ROOT / case["name"]
        case_results.append(run_raw_case(case, case_dir))

    sequence_ok = check_sequence()
    check_error_contract()
    performance_ok = check_performance_and_memory()

    passed_checks = sum(1 for record in CHECKS if record["passed"])
    failed_checks = len(CHECKS) - passed_checks
    all_passed = failed_checks == 0 and all(case_results) and sequence_ok and performance_ok
    write_report(started, all_passed)

    print(f"\nbc1guard acceptance: {passed_checks}/{len(CHECKS)} checks passed")
    print(f"cases: {sum(c['passed'] for c in CASE_SUMMARIES)}/{len(CASE_SUMMARIES)} passed")
    print(f"report: {REPORT_PATH}")
    return 0 if all_passed else 1


def write_report(started: str, all_passed: bool) -> None:
    passed = sum(1 for record in CHECKS if record["passed"])
    report = {
        "schema": "bc1guard-acceptance-report/v1",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "overall_passed": all_passed,
        "check_count": len(CHECKS),
        "passed_count": passed,
        "failed_count": len(CHECKS) - passed,
        "cases": CASE_SUMMARIES,
        "checks": CHECKS,
        "benchmark_report": str(BENCH_REPORT.relative_to(ROOT)) if BENCH_REPORT.exists() else None,
        "memory_report": str(MEMORY_REPORT.relative_to(ROOT)) if MEMORY_REPORT.exists() else None,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
