"""Command-line interface for spatial autocorrelation audits."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .benchmark import run_benchmark
from .errors import SpatialAuditError
from .io import audit_input, write_json_report
from .options import AuditOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spatial-audit",
        description="Audit Moran's I, weight identity, boundary edges, valid cells, and significance.",
    )
    parser.add_argument("--version", action="version", version=f"spatial-audit {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="audit a JSON or JSONL batch")
    audit_parser.add_argument("input", help="JSON payload, JSONL shard file, or directory")
    audit_parser.add_argument("--output", "-o", help="write the JSON report here")
    audit_parser.add_argument("--alpha", type=float, default=0.05)
    audit_parser.add_argument(
        "--significance-method",
        choices=["auto", "analytic", "exact_permutation"],
        default="auto",
    )
    audit_parser.add_argument(
        "--boundary-scope",
        choices=["auto", "declared", "outer_perimeter", "all"],
        default="auto",
    )
    audit_parser.add_argument(
        "--include-boundary-edges",
        action="store_true",
        help="include the accepted boundary edge checks in the report",
    )
    audit_parser.add_argument(
        "--include-weight-entries",
        action="store_true",
        help="include canonical merged weight entries in the report",
    )
    audit_parser.add_argument(
        "--strict",
        action="store_true",
        help="return exit code 3 when boundary verification reports a contradiction",
    )

    bench_parser = subparsers.add_parser("benchmark", help="run the throughput benchmark")
    bench_parser.add_argument("--side", type=int, default=708)
    bench_parser.add_argument("--repeats", type=int, default=3)
    bench_parser.add_argument("--output", "-o", default="verification/benchmark-report.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "audit":
            options = AuditOptions(
                alpha=args.alpha,
                significance_method=args.significance_method,
                boundary_scope=args.boundary_scope,
                include_boundary_edges=args.include_boundary_edges,
                include_weight_entries=args.include_weight_entries,
                strict=args.strict,
            )
            report = audit_input(args.input, options=options)
            rendered = write_json_report(report, args.output)
            if args.output:
                print(rendered)
            else:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.strict and report["audit_status"] == "verification_failed":
                return 3
            return 0

        result = run_benchmark(side=args.side, repeats=args.repeats, output=args.output)
        print(
            json.dumps(
                {
                    "threshold_passed": result["threshold_passed"],
                    "relations": result["measured_relation_count"],
                    "audit_slowest_relations_per_second": round(
                        result["audit_slowest_relations_per_second"], 1
                    ),
                    "audit_median_relations_per_second": round(
                        result["audit_median_relations_per_second"], 1
                    ),
                    "output": args.output,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if result["threshold_passed"] else 1
    except SpatialAuditError as exc:
        print(f"spatial-audit: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
