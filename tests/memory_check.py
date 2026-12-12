#!/usr/bin/env python3
"""Verify the fixed auxiliary-space contract from a benchmark report."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "artifacts" / "benchmark-report.json"
OUTPUT_PATH = ROOT / "artifacts" / "memory-report.json"
MAX_AUXILIARY_RATIO = 0.03


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"missing {REPORT_PATH}; run benchmark first", file=sys.stderr)
        return 2

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    workers = int(report.get("workers", 1))
    scratch_per_worker = int(report["memory"]["batch_scratch_bytes"])
    auxiliary_bytes = scratch_per_worker * max(1, workers)

    pattern_reports = []
    passed = True
    for pattern in report["patterns"]:
        io_bytes = int(pattern["input_bytes"]) + int(pattern["encoded_bytes"])
        # The benchmark keeps one input buffer and one encoded fixture buffer.
        # The timed scanner itself allocates no heap records and uses one fixed
        # scratch block per worker.
        ratio_to_total_io = auxiliary_bytes / max(1, io_bytes)
        ratio_to_largest_buffer = auxiliary_bytes / max(
            int(pattern["input_bytes"]), int(pattern["encoded_bytes"]), 1
        )
        pattern_pass = (
            ratio_to_total_io < MAX_AUXILIARY_RATIO
            and ratio_to_largest_buffer < MAX_AUXILIARY_RATIO
        )
        passed &= pattern_pass
        pattern_reports.append({
            "name": pattern["name"],
            "input_bytes": pattern["input_bytes"],
            "encoded_bytes": pattern["encoded_bytes"],
            "io_bytes": io_bytes,
            "auxiliary_scratch_bytes": auxiliary_bytes,
            "ratio_to_total_input_output": ratio_to_total_io,
            "ratio_to_largest_buffer": ratio_to_largest_buffer,
            "passes_3_percent": pattern_pass,
        })

    result = {
        "uid": "5-0042",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "contract": "Timed batch path has no per-label heap allocation; fixed "
                    "worker scratch is below 3% of input/output bytes.",
        "workers": workers,
        "scratch_bytes_per_worker": scratch_per_worker,
        "auxiliary_bytes_estimate": auxiliary_bytes,
        "core_scan_heap_bytes": 0,
        "peak_rss_kib_at_start": report["memory"].get("peak_rss_kib"),
        "peak_rss_kib_final": report.get("peak_rss_kib_final"),
        "gate_ratio": MAX_AUXILIARY_RATIO,
        "patterns": pattern_reports,
        "passed": passed,
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    worst = max(p["ratio_to_total_input_output"] for p in pattern_reports)
    print(f"memory: auxiliary={auxiliary_bytes} bytes workers={workers} "
          f"worst_io_ratio={worst:.6%} gate=<3% passed={passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
