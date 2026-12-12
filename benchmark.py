#!/usr/bin/env python3
"""Top-level benchmark entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rgb565plane.benchmarking import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="RGB565 A1 pack/restore benchmark")
    parser.add_argument("--pixels", type=int, default=1_048_576)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path, default=Path("artifacts/benchmark-report.json"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(pixels=args.pixels, frame_count=args.frames, repeats=args.repeats)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not report["speed_gate_passed"]:
        print("BENCHMARK GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
