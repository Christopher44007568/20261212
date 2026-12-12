#!/usr/bin/env python3
"""End-to-end acceptance checks for the RGB565 A1 batch toolkit.

Run:
    python3 acceptance.py

The script uses only the Python standard library.  It builds the C11 kernel
through the package loader and writes artifacts/acceptance-report.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rgb565plane.bundle import restore_bundle, write_packed_bundle
from rgb565plane.codec import ensure_native_library, pack_batch, pack_frame, restore_packed
from rgb565plane.errors import BundleFormatError, FrameDecodeError
from rgb565plane.model import Frame
from rgb565plane.pipeline import pack_directory
from rgb565plane.reference import (
    edge_role,
    iter_pixel_records,
    pack_frame_naive,
    restore_frame_naive,
)
from rgb565plane.benchmarking import run_benchmark

ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ARTIFACTS / "acceptance-report.json"


class Reporter:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.cases: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, detail: Any = None) -> bool:
        record = {"name": name, "passed": bool(passed), "detail": detail}
        self.checks.append(record)
        if not passed:
            print(f"FAIL {name}: {json.dumps(detail, ensure_ascii=False)[:1200]}")
        return bool(passed)

    def case(self, name: str, function: Callable[[], dict[str, Any] | None]) -> None:
        try:
            detail = function() or {}
            self.cases.append({"name": name, "passed": True, "detail": detail})
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001 - acceptance must record every failure
            detail = {"error": str(exc), "traceback": traceback.format_exc()[-6000:]}
            self.cases.append({"name": name, "passed": False, "detail": detail})
            self.checks.append({"name": f"case:{name}", "passed": False, "detail": detail})
            print(f"FAIL CASE {name}: {exc}")


def oracle_rgb565(r: int, g: int, b: int) -> tuple[int, int, int, int]:
    red5 = r >> 3
    green6 = g >> 2
    blue5 = b >> 3
    word = (red5 << 11) | (green6 << 5) | blue5
    red = (red5 << 3) | (red5 >> 2)
    green = (green6 << 2) | (green6 >> 4)
    blue = (blue5 << 3) | (blue5 >> 2)
    return word, red, green, blue


def deterministic_rgba(width: int, height: int, seed: int = 0) -> bytes:
    pixel_count = width * height
    data = bytearray(pixel_count * 4)
    alpha_choices = (0, 1, 63, 127, 128, 191, 254, 255)
    for index in range(pixel_count):
        offset = index * 4
        data[offset] = (index * 37 + seed * 13 + width) & 0xFF
        data[offset + 1] = (index * 91 + seed * 7 + height) & 0xFF
        data[offset + 2] = (index * 17 + seed * 29 + (index >> 3)) & 0xFF
        data[offset + 3] = alpha_choices[(index + seed) % len(alpha_choices)]
    return bytes(data)


def expected_restored(frame: Frame) -> bytes:
    output = bytearray(frame.width * frame.height * 4)
    for index in range(frame.pixel_count):
        offset = index * 4
        r = frame.rgba[offset]
        g = frame.rgba[offset + 1]
        b = frame.rgba[offset + 2]
        a = frame.rgba[offset + 3]
        _, red, green, blue = oracle_rgb565(r, g, b)
        alpha = 0 if a < frame.alpha_threshold else 255
        output[offset] = red
        output[offset + 1] = green
        output[offset + 2] = blue
        output[offset + 3] = alpha
    return bytes(output)


def expected_alpha_plane(frame: Frame) -> bytes:
    row_bytes = (frame.width + 7) // 8
    alpha = bytearray(frame.height * row_bytes)
    for index in range(frame.pixel_count):
        if frame.rgba[index * 4 + 3] < frame.alpha_threshold:
            x = index % frame.width
            y = index // frame.width
            alpha[y * row_bytes + (x >> 3)] |= 1 << (7 - (x & 7))
    return bytes(alpha)


def run_cli(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "rgb565plane", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def check_known_channel_identity(report: Reporter) -> None:
    colors = [
        (255, 0, 0, 255, 0xF800, (255, 0, 0)),
        (0, 255, 0, 255, 0x07E0, (0, 255, 0)),
        (0, 0, 255, 255, 0x001F, (0, 0, 255)),
        (255, 255, 255, 255, 0xFFFF, (255, 255, 255)),
        (0, 0, 0, 255, 0x0000, (0, 0, 0)),
        (255, 0, 0, 0, 0xF800, (255, 0, 0)),
        (123, 45, 67, 1, None, None),
    ]
    for r, g, b, a, expected_word, expected_rgb in colors:
        frame = Frame(f"color-{r}-{g}-{b}-{a}", 1, 1, bytes((r, g, b, a)), alpha_threshold=128)
        naive = pack_frame_naive(frame)
        fast = pack_frame(frame, backend="native")
        word = fast.color[0] | (fast.color[1] << 8)
        expected_w = expected_word or oracle_rgb565(r, g, b)[0]
        report.check(
            f"rgb565-word-{r}-{g}-{b}-a{a}",
            word == expected_w and fast.color == naive.color and fast.alpha == naive.alpha,
            {
                "actual_word": hex(word),
                "expected_word": hex(expected_w),
                "color_bytes": fast.color.hex(),
                "alpha_bytes": fast.alpha.hex(),
            },
        )
        restored = restore_packed(fast, backend="native")
        if expected_rgb is not None:
            report.check(
                f"expanded-rgb-{r}-{g}-{b}-a{a}",
                tuple(restored[:3]) == expected_rgb,
                {"actual": list(restored[:3]), "expected": list(expected_rgb)},
            )
        expected_alpha = 1 if a < 128 else 0
        actual_bit = (fast.alpha[0] >> 7) & 1
        report.check(
            f"separate-alpha-bit-{r}-{g}-{b}-a{a}",
            actual_bit == expected_alpha,
            {"alpha_byte": fast.alpha.hex(), "alpha_bit": actual_bit, "expected": expected_alpha},
        )


def check_geometry_matrix(report: Reporter, work: Path) -> None:
    geometries = [
        (1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 3),
        (5, 2), (2, 5), (7, 4), (4, 7), (15, 1), (1, 15), (16, 16),
        (17, 13), (31, 3), (33, 5), (63, 2), (65, 1), (97, 3), (100, 3),
    ]
    for width, height in geometries:
        name = f"geometry-{width}x{height}"
        rgba = deterministic_rgba(width, height, seed=width * 7 + height)
        frame = Frame(name, width, height, rgba)
        naive_packed = pack_frame_naive(frame)
        fast_packed = pack_frame(frame, frame_index=0, backend="native")
        expected_alpha = expected_alpha_plane(frame)
        expected_rgba = expected_restored(frame)
        native_rgba = restore_packed(fast_packed, backend="native")
        naive_rgba = restore_frame_naive(naive_packed)
        row_bytes = (width + 7) // 8

        report.check(
            f"{name}:packed-planes-match-oracle",
            fast_packed.color == naive_packed.color
            and fast_packed.alpha == expected_alpha
            and fast_packed.color == naive_packed.color,
            {
                "color_len": len(fast_packed.color),
                "alpha_len": len(fast_packed.alpha),
                "expected_alpha_len": len(expected_alpha),
            },
        )
        report.check(
            f"{name}:restored-pixels-match-independent-oracle",
            native_rgba == expected_rgba and naive_rgba == expected_rgba,
            {
                "first_native_diff": next(
                    (i for i, (x, y) in enumerate(zip(native_rgba, expected_rgba)) if x != y),
                    None,
                ),
                "lengths": [len(native_rgba), len(expected_rgba)],
            },
        )

        padding_ok = True
        padding_details = []
        for y in range(height):
            row = fast_packed.alpha[y * row_bytes:(y + 1) * row_bytes]
            padding_bits = row_bytes * 8 - width
            if padding_bits:
                last_mask = (0xFF << (8 - (width % 8))) & 0xFF if width % 8 else 0
                padding_byte = row[-1] & (~last_mask & 0xFF)
                if padding_byte:
                    padding_ok = False
                    padding_details.append({"row": y, "padding_byte": padding_byte})
        report.check(
            f"{name}:row-aligned-padding-is-zero", padding_ok, padding_details or "ok"
        )

        interval = fast_packed.writable_interval
        interval_ok = (
            interval is not None
            and interval.pixel_count == width * height
            and interval.color_byte_end_exclusive == width * height * 2
            and interval.alpha_byte_end_exclusive == height * row_bytes
            and len(interval.rows) == height
            and all(
                row.pixel_start == y * width
                and row.pixel_end_exclusive == (y + 1) * width
                and row.alpha_byte_start == y * row_bytes
                and row.alpha_byte_end_exclusive == (y + 1) * row_bytes
                and row.valid_bit_count == width
                and row.padding_bit_count == row_bytes * 8 - width
                for y, row in enumerate(interval.rows)
            )
        )
        report.check(f"{name}:writable-interval-exact", interval_ok, interval.to_dict() if interval else None)

        records = list(iter_pixel_records(fast_packed, batch_id="matrix"))
        last = records[-1]
        first = records[0]
        report.check(
            f"{name}:pixel-identity-and-edge",
            len(records) == width * height
            and first["pixel_index"] == 0 and first["x"] == 0 and first["y"] == 0
            and last["pixel_index"] == width * height - 1
            and last["x"] == width - 1 and last["y"] == height - 1
            and last["edge"]["right"] and last["edge"]["bottom"]
            and last["edge"]["role"] == edge_role(width - 1, height - 1, width, height)
            and first["edge"]["role"] == edge_role(0, 0, width, height)
            and all(set(("red", "green", "blue", "transparent", "pixel_index",
                         "writable_interval", "row_writable_interval", "error")).issubset(record)
                   for record in records),
            {"first_edge": first["edge"], "last_edge": last["edge"], "record_count": len(records)},
        )

    # Explicit black and white identity matrices.
    for width, height in [(1, 1), (2, 3), (3, 2), (5, 5), (31, 17)]:
        black = Frame(f"black-{width}x{height}", width, height, bytes([0, 0, 0, 255]) * width * height)
        white = Frame(f"white-{width}x{height}", width, height, bytes([255, 255, 255, 255]) * width * height)
        bp = pack_frame(black, backend="native")
        wp = pack_frame(white, backend="native")
        br = restore_packed(bp, backend="native")
        wr = restore_packed(wp, backend="native")
        report.check(
            f"all-black-{width}x{height}",
            bp.color == bytes(width * height * 2)
            and bp.alpha == bytes(height * ((width + 7) // 8))
            and br == bytes([0, 0, 0, 255]) * width * height,
        )
        report.check(
            f"all-white-{width}x{height}",
            wp.color == b"\xff\xff" * width * height
            and wp.alpha == bytes(height * ((width + 7) // 8))
            and wr == bytes([255, 255, 255, 255]) * width * height,
        )


def check_duplicates_and_calls(report: Reporter, work: Path) -> None:
    content = deterministic_rgba(4, 3, seed=99)
    frames = [
        Frame("duplicate-same-id", 4, 3, content),
        Frame("duplicate-same-id", 4, 3, content),
        Frame("duplicate-distinct-id", 4, 3, content),
    ]
    packed = pack_batch(frames, backend="native")
    report.check(
        "duplicate-frames-pack-identical-planes",
        packed[0].color == packed[1].color == packed[2].color
        and packed[0].alpha == packed[1].alpha == packed[2].alpha
        and [item.frame_index for item in packed] == [0, 1, 2],
    )
    bundle = work / "duplicate-bundle"
    manifest = write_packed_bundle(bundle, packed, batch_id="duplicate")
    duplicate_groups = manifest["duplicate_content_groups"]
    report.check(
        "duplicate-content-group-recorded",
        len(duplicate_groups) == 1 and len(duplicate_groups[0]["frames"]) == 3,
        duplicate_groups,
    )
    result = restore_bundle(bundle, work / "duplicate-out", backend="native")
    expected = expected_restored(frames[0])
    report.check(
        "duplicate-frames-restore-independently",
        result.ok and len(result.frames) == 3
        and all(frame.rgba == expected for frame in result.frames)
        and {frame.frame_id for frame in result.frames} == {"duplicate-same-id", "duplicate-distinct-id"},
        result.report()["failures"],
    )

    sequence = [
        Frame("call-1x1-red", 1, 1, bytes((255, 0, 0, 255))),
        Frame("call-3x3-random", 3, 3, deterministic_rgba(3, 3, 1)),
        Frame("call-1x1-transparent-blue", 1, 1, bytes((0, 0, 255, 0))),
        Frame("call-5x2-random", 5, 2, deterministic_rgba(5, 2, 2)),
        Frame("call-2x7-white", 2, 7, bytes((255, 255, 255, 255)) * 14),
    ]
    for iteration in range(20):
        frame = sequence[iteration % len(sequence)]
        packed_once = pack_frame(frame, iteration, backend="native")
        restored = restore_packed(packed_once, backend="native")
        if restored != expected_restored(frame):
            report.check("consecutive-in-process-calls", False, {"iteration": iteration, "frame": frame.frame_id})
            return
    report.check("20-consecutive-changing-calls-match-oracle", True, {"iterations": 20})

    first = work / "call-bundle-a"
    second = work / "call-bundle-b"
    write_packed_bundle(first, pack_batch(sequence[:2], backend="native"), batch_id="a")
    write_packed_bundle(second, pack_batch(sequence[2:], backend="native"), batch_id="b")
    result_a = restore_bundle(first, work / "call-out-a", backend="native")
    result_b = restore_bundle(second, work / "call-out-b", backend="native")
    report.check(
        "consecutive-bundle-calls-no-state-cross-talk",
        result_a.ok and result_b.ok
        and result_a.frames[0].rgba == expected_restored(sequence[0])
        and result_b.frames[0].rgba == expected_restored(sequence[2])
        and result_b.frames[1].rgba == expected_restored(sequence[3]),
        {"a": result_a.report()["failures"], "b": result_b.report()["failures"]},
    )


def check_missing_and_corrupt_planes(report: Reporter, work: Path) -> None:
    good_before = Frame("good-before", 2, 2, deterministic_rgba(2, 2, 11))
    bad = Frame("odd-tail-bad", 9, 3, deterministic_rgba(9, 3, 12))
    good_after = Frame("good-after", 3, 2, deterministic_rgba(3, 2, 13))
    packed = pack_batch([good_before, bad, good_after], backend="native")
    bundle = work / "corrupt-bundle"
    write_packed_bundle(bundle, packed, batch_id="corrupt")

    alpha_path = bundle / "frames" / "0001-odd-tail-bad.alpha.a1"
    original_alpha = alpha_path.read_bytes()
    alpha_path.write_bytes(original_alpha[:-1])
    result = restore_bundle(bundle, work / "corrupt-out", backend="native")
    report.check(
        "truncated-odd-alpha-tail-reports-failure-and-continues",
        len(result.failures) == 1
        and result.failures[0].code == "alpha_plane_truncated"
        and result.failures[0].frame_id == "odd-tail-bad"
        and len(result.frames) == 2
        and result.frames[0].frame_id == "good-before"
        and result.frames[1].frame_id == "good-after"
        and result.frames[1].rgba == expected_restored(good_after),
        result.report(),
    )

    # Missing alpha file.
    missing_bundle = work / "missing-alpha"
    write_packed_bundle(missing_bundle, [packed[0], packed[1]], batch_id="missing")
    (missing_bundle / "frames" / "0001-odd-tail-bad.alpha.a1").unlink()
    result_missing = restore_bundle(missing_bundle, work / "missing-out", backend="native")
    report.check(
        "missing-transparent-plane-is-failure-not-hole-fill",
        len(result_missing.failures) == 1
        and result_missing.failures[0].code == "missing_alpha_file"
        and len(result_missing.frames) == 1
        and result_missing.frames[0].frame_id == "good-before",
        result_missing.report(),
    )

    # Truncated color plane.
    color_bundle = work / "truncated-color"
    write_packed_bundle(color_bundle, [packed[0]], batch_id="color")
    color_file = color_bundle / "frames" / "0000-good-before.color.rgb565"
    color_file.write_bytes(color_file.read_bytes()[:-1])
    result_color = restore_bundle(color_bundle, work / "color-out", backend="native")
    report.check(
        "truncated-rgb565-color-plane-reports-code",
        len(result_color.failures) == 1 and result_color.failures[0].code == "color_plane_truncated",
        result_color.report(),
    )

    # Checksum corruption in an otherwise length-valid alpha plane.
    checksum_bundle = work / "bad-checksum"
    write_packed_bundle(checksum_bundle, [packed[1]], batch_id="checksum")
    alpha_file = checksum_bundle / "frames" / "0001-odd-tail-bad.alpha.a1"
    corrupted = bytearray(alpha_file.read_bytes())
    corrupted[0] ^= 0x01
    alpha_file.write_bytes(bytes(corrupted))
    result_checksum = restore_bundle(checksum_bundle, work / "checksum-out", backend="native")
    report.check(
        "corrupt-alpha-byte-fails-checksum",
        len(result_checksum.failures) == 1
        and result_checksum.failures[0].code == "alpha_checksum_mismatch",
        result_checksum.report(),
    )

    # Fatal manifest format errors.
    bad_manifest = work / "bad-manifest"
    write_packed_bundle(bad_manifest, [packed[0]], batch_id="bad-manifest")
    manifest_path = bad_manifest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        restore_bundle(bad_manifest, work / "bad-manifest-out", backend="native")
        manifest_error = None
    except BundleFormatError as exc:
        manifest_error = exc.code
    report.check("unsupported-manifest-version-is-fatal", manifest_error == "invalid_bundle", manifest_error)

    # Direct invalid frame validation has a stable failure reason.
    try:
        Frame("bad-length", 2, 2, b"too-short")
        validation_error = None
    except Exception as exc:  # noqa: BLE001
        validation_error = getattr(exc, "code", type(exc).__name__)
    report.check("invalid-rgba-length-rejected", validation_error == "invalid_frame", validation_error)


def check_cli_and_records(report: Reporter, work: Path) -> None:
    input_dir = work / "cli-input"
    input_dir.mkdir()
    black = bytes([0, 0, 0, 255]) * (2 * 2)
    white = bytes([255, 255, 255, 255]) * 3
    color = deterministic_rgba(4, 3, seed=2026)
    (input_dir / "black_2x2.rgba").write_bytes(black)
    (input_dir / "white_3x1.rgba").write_bytes(white)
    (input_dir / "color_4x3.rgba").write_bytes(color)
    manifest = {
        "schema": "rgb565plane-input/v1",
        "frames": [
            {"id": "cli-black", "width": 2, "height": 2, "path": "black_2x2.rgba"},
            {"id": "cli-white", "width": 3, "height": 1, "path": "white_3x1.rgba"},
            {"id": "cli-color-a", "width": 4, "height": 3, "path": "color_4x3.rgba"},
            {"id": "cli-color-duplicate", "width": 4, "height": 3, "path": "color_4x3.rgba"},
        ],
    }
    (input_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    bundle = work / "cli-bundle"
    pack_proc = run_cli(["pack", str(input_dir), str(bundle), "--backend", "native"])
    report.check(
        "cli-pack-exit-zero",
        pack_proc.returncode == 0 and (bundle / "manifest.json").is_file(),
        {"returncode": pack_proc.returncode, "stdout": pack_proc.stdout[-2000:], "stderr": pack_proc.stderr[-4000:]},
    )
    if pack_proc.returncode != 0:
        return

    out = work / "cli-restored"
    restore_proc = run_cli(["restore", str(bundle), str(out), "--backend", "native"])
    report.check(
        "cli-restore-exit-zero",
        restore_proc.returncode == 0 and (out / "restore-report.json").is_file()
        and (out / "pixel-records.jsonl").is_file(),
        {"returncode": restore_proc.returncode, "stdout": restore_proc.stdout[-2000:], "stderr": restore_proc.stderr[-4000:]},
    )
    if restore_proc.returncode != 0:
        return

    restore_report = json.loads((out / "restore-report.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (out / "pixel-records.jsonl").read_text(encoding="utf-8").splitlines()]
    expected_counts = 4 + 3 + 12 + 12
    report.check(
        "cli-report-and-jsonl-counts",
        restore_report["restored_frame_count"] == 4
        and restore_report["failed_frame_count"] == 0
        and len(records) == expected_counts,
        {"report": restore_report["frames"], "record_count": len(records)},
    )

    expected_by_frame = {
        "cli-black": expected_restored(Frame("cli-black", 2, 2, black)),
        "cli-white": expected_restored(Frame("cli-white", 3, 1, white)),
        "cli-color-a": expected_restored(Frame("cli-color-a", 4, 3, color)),
        "cli-color-duplicate": expected_restored(Frame("cli-color-duplicate", 4, 3, color)),
    }
    output_files = sorted((out).glob("*.rgba"))
    report.check(
        "cli-raw-rgba-files-pixel-exact",
        len(output_files) == 4
        and all(path.read_bytes() == expected_by_frame[frame_id]
                for path, frame_id in zip(output_files, ["cli-black", "cli-white", "cli-color-a", "cli-color-duplicate"])),
        [path.name for path in output_files],
    )

    required_record_keys = {
        "red", "green", "blue", "transparent", "pixel_index", "writable_interval",
        "row_writable_interval", "error", "alpha_bit", "edge",
    }
    report.check(
        "cli-pixel-records-contain-required-fields",
        all(required_record_keys.issubset(record) and record["error"] is None for record in records),
        sorted(records[0].keys()) if records else None,
    )

    selftest = run_cli(["selftest", "--backend", "native"])
    report.check("cli-selftest", selftest.returncode == 0, {"stdout": selftest.stdout, "stderr": selftest.stderr})

    # A second consecutive CLI pack/restore uses a fresh output directory.
    bundle_two = work / "cli-bundle-two"
    out_two = work / "cli-restored-two"
    pack_two = run_cli(["pack", str(input_dir), str(bundle_two), "--backend", "native"])
    restore_two = run_cli(["restore", str(bundle_two), str(out_two), "--backend", "native"])
    report.check(
        "consecutive-cli-runs",
        pack_two.returncode == 0 and restore_two.returncode == 0
        and (out_two / "pixel-records.jsonl").stat().st_size > 0,
        {"pack": pack_two.stderr[-1000:], "restore": restore_two.stderr[-1000:]},
    )

    # CLI surfaces frame failure reasons with a non-zero batch-completion code.
    bad_out = work / "cli-bad-out"
    bad_restore = run_cli(["restore", str(work / "corrupt-bundle"), str(bad_out), "--backend", "native"])
    bad_report_path = bad_out / "restore-report.json"
    bad_report = json.loads(bad_report_path.read_text(encoding="utf-8")) if bad_report_path.exists() else {}
    report.check(
        "cli-malformed-bundle-reports-failure-reason",
        bad_restore.returncode == 3 and bad_report.get("failed_frame_count") == 1
        and bad_report["failures"][0]["code"] == "alpha_plane_truncated",
        {"returncode": bad_restore.returncode, "stdout": bad_restore.stdout[-2000:], "stderr": bad_restore.stderr[-2000:]},
    )


def check_performance_and_memory(report: Reporter) -> None:
    benchmark = run_benchmark(pixels=262_144, frame_count=1, repeats=3, warmup=1)
    report.check(
        "lightweight-10x-speed-gate",
        benchmark["correctness_passed"] and benchmark["speed_gate_passed"],
        {
            "speedup_median": benchmark["speedup_median_ratio"],
            "fast_median": benchmark["fast_median_seconds"],
            "naive_median": benchmark["naive_median_seconds"],
            "required": benchmark["required_speedup"],
        },
    )

    memory_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "memory_budget.py"),
            "--width", "2048",
            "--height", "2048",
            "--json-out",
            str(ARTIFACTS / "memory-report.json"),
            "--check",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    memory_detail: Any = {"returncode": memory_proc.returncode, "stderr": memory_proc.stderr[-2000:]}
    memory_report_path = ARTIFACTS / "memory-report.json"
    if memory_report_path.exists():
        memory = json.loads(memory_report_path.read_text(encoding="utf-8"))
        memory_detail["ratio"] = memory.get("auxiliary_ratio")
        memory_detail["gate"] = memory.get("memory_gate_passed")
    report.check("streaming-5-percent-memory-gate", memory_proc.returncode == 0, memory_detail)


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    reporter = Reporter()

    reporter.case("build-native-kernel", lambda: (ensure_native_library(), {"library": "lib/librgb565plane.so"})[1])
    with tempfile.TemporaryDirectory(prefix="rgb565-accept-", dir=ARTIFACTS) as temporary:
        work = Path(temporary)
        reporter.case("known-channel-and-transparent-identity", lambda: check_known_channel_identity(reporter))
        reporter.case("odd-even-geometry-edge-matrix", lambda: check_geometry_matrix(reporter, work))
        reporter.case("duplicate-frames-and-consecutive-calls", lambda: check_duplicates_and_calls(reporter, work))
        reporter.case("missing-vacant-and-corrupt-planes", lambda: check_missing_and_corrupt_planes(reporter, work))
        reporter.case("cli-batch-pack-restore-records", lambda: check_cli_and_records(reporter, work))
        reporter.case("performance-and-memory-gates", lambda: check_performance_and_memory(reporter))

    failed_checks = [check for check in reporter.checks if not check["passed"]]
    failed_cases = [case for case in reporter.cases if not case["passed"]]
    finished = datetime.now(timezone.utc).isoformat()
    report = {
        "schema": "rgb565plane-acceptance-report/v1",
        "started_at_utc": started,
        "finished_at_utc": finished,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "root": str(ROOT),
        "overall_passed": not failed_checks and not failed_cases,
        "check_count": len(reporter.checks),
        "passed_count": len(reporter.checks) - len(failed_checks),
        "failed_count": len(failed_checks),
        "case_count": len(reporter.cases),
        "passed_case_count": len(reporter.cases) - len(failed_cases),
        "cases": reporter.cases,
        "checks": reporter.checks,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nAcceptance: {report['passed_count']}/{report['check_count']} checks passed, "
        f"{report['passed_case_count']}/{report['case_count']} cases passed"
    )
    print(f"Report: {REPORT_PATH}")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
