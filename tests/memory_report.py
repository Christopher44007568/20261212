#!/usr/bin/env python3
"""Check the bounded auxiliary-space contract from a benchmark JSON report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "artifacts" / "benchmark-report.json"
OUTPUT_PATH = ROOT / "artifacts" / "memory-report.json"


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    memory = report["memory"]
    scratch = int(memory["parallel_bounded_stack_bytes"])
    core_heap = int(memory["core_internal_heap_bytes"])

    pattern_reports = []
    passed = core_heap == 0

    for pattern in report["patterns"]:
        count = int(pattern["count"])
        encoded_bytes = int(pattern["encoded_bytes"])
        decoded_value_bytes = count * 8

        # The encoder's requested output is the wire stream. The decoder's
        # requested output is the uint64 value array. The parallel control
        # storage is a fixed bound independent of batch size.
        encoder_ratio = scratch / max(1, encoded_bytes)
        decoder_ratio = scratch / max(1, decoded_value_bytes)
        pattern_pass = encoder_ratio < 0.05 and decoder_ratio < 0.05
        passed = passed and pattern_pass
        pattern_reports.append(
            {
                "name": pattern["name"],
                "encoded_output_bytes": encoded_bytes,
                "decoded_value_output_bytes": decoded_value_bytes,
                "bounded_scratch_bytes": scratch,
                "encoder_auxiliary_ratio": encoder_ratio,
                "decoder_auxiliary_ratio": decoder_ratio,
                "passes_5_percent": pattern_pass,
            }
        )

    result = {
        "uid": "5-0046",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "contract": "No core heap allocation; parallel control storage is bounded and below 5% of each required output.",
        "core_internal_heap_bytes": core_heap,
        "bounded_parallel_scratch_bytes": scratch,
        "peak_rss_kib": memory.get("peak_rss_kib"),
        "patterns": pattern_reports,
        "passed": passed,
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"memory: scratch={scratch} bytes core_heap={core_heap} "
        f"max_ratio={max(max(p['encoder_auxiliary_ratio'], p['decoder_auxiliary_ratio']) for p in pattern_reports):.6%} "
        f"passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
