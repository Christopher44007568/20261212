#!/usr/bin/env python3
"""One-command acceptance entry point for the distance-correlation component."""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dcor_audit.verification import run_acceptance  # noqa: E402


def main() -> int:
    quick = "--quick" in sys.argv[1:]
    report = run_acceptance(quick=quick)
    print(
        f"Acceptance checks: {report['passed_count']}/{report['check_count']} passed; "
        f"elapsed {report['elapsed_seconds']:.2f}s"
    )
    summary = report.get("benchmark_summary", {})
    if summary:
        print(
            f"Benchmark median {summary['kernel_median_pairs_per_second']:.0f} pairs/s "
            f"(gate {300_000}), workspace ratio {summary['workspace_ratio']:.6f} "
            f"(gate < 0.25)"
        )
    print(f"Report written to {ROOT / 'artifacts' / 'acceptance-report.json'}")
    if not report["passed"]:
        for check in report["checks"]:
            if not check["passed"]:
                print(f"FAILED: {check['name']}: {check.get('error', check.get('actual'))}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
