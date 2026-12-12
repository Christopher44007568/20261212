#!/usr/bin/env python3
"""Run the full-pipeline throughput gate and write a JSON report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial_audit.benchmark import run_benchmark


def main() -> int:
    report_path = ROOT / "verification" / "benchmark-report.json"
    result = run_benchmark(side=708, repeats=7, output=report_path)
    print(f"report: {report_path}")
    print(
        "threshold={threshold} slowest={slowest:.0f} median={median:.0f} "
        "relations/s for {relations} relations".format(
            threshold=result["threshold_relations_per_second"],
            slowest=result["audit_slowest_relations_per_second"],
            median=result["audit_median_relations_per_second"],
            relations=result["measured_relation_count"],
        )
    )
    return 0 if result["threshold_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
