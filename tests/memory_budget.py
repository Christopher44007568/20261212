#!/usr/bin/env python3
"""Measure streaming auxiliary memory against the 5% budget."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rgb565plane.native import build_library
from rgb565plane.streaming import (
    pack_rgba_file,
    restore_rgba_file,
    streaming_scratch_bytes,
)

LIMIT = 0.05


def read_rss_kib() -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def read_hwm_kib() -> int:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--height", type=int, default=4096)
    parser.add_argument("--json-out", type=Path, default=ROOT / "artifacts" / "memory-report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    build_library()
    width, height = args.width, args.height
    pixel_count = width * height
    alpha_bytes = height * ((width + 7) // 8)
    input_bytes = pixel_count * 4
    color_bytes = pixel_count * 2
    output_bytes = pixel_count * 4
    io_bytes = input_bytes + output_bytes + 2 * (color_bytes + alpha_bytes)

    rss_before_kib = read_rss_kib()
    with tempfile.TemporaryDirectory(prefix="rgb565-memory-", dir=ROOT / "artifacts") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "input.rgba"
        color_path = tmp_path / "frame.color.rgb565"
        alpha_path = tmp_path / "frame.alpha.a1"
        restored_path = tmp_path / "restored.rgba"

        row_pattern = bytes(range(256)) * ((width * 4 + 255) // 256)
        row_pattern = row_pattern[: width * 4]
        with input_path.open("wb") as handle:
            for _ in range(height):
                handle.write(row_pattern)

        pack_stats = pack_rgba_file(
            input_path, color_path, alpha_path, width, height, alpha_threshold=128
        )
        restore_stats = restore_rgba_file(
            color_path, alpha_path, restored_path, width, height
        )
        if restored_path.stat().st_size != output_bytes:
            raise RuntimeError("streaming restoration produced an unexpected file size")

    peak_hwm_kib = read_hwm_kib()
    rss_delta_bytes = max(0, peak_hwm_kib - rss_before_kib) * 1024
    scratch_bytes = streaming_scratch_bytes(width)
    auxiliary_bytes = max(rss_delta_bytes, scratch_bytes)
    ratio = auxiliary_bytes / io_bytes
    passed = ratio <= LIMIT

    report = {
        "schema": "rgb565plane-memory-report/v1",
        "width": width,
        "height": height,
        "pixel_count": pixel_count,
        "input_bytes": input_bytes,
        "color_bytes": color_bytes,
        "alpha_bytes": alpha_bytes,
        "restored_bytes": output_bytes,
        "logical_io_bytes": io_bytes,
        "rss_before_kib": rss_before_kib,
        "peak_rss_hwm_kib": peak_hwm_kib,
        "rss_delta_bytes": rss_delta_bytes,
        "streaming_scratch_bytes": scratch_bytes,
        "auxiliary_bytes_estimate": auxiliary_bytes,
        "auxiliary_ratio": ratio,
        "required_auxiliary_ratio_max": LIMIT,
        "memory_gate_passed": passed,
        "pack_stats": pack_stats,
        "restore_stats": restore_stats,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not passed:
        print("MEMORY GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
