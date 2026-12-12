"""Command-line interface for JSON distance-correlation jobs."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .core import DcorValidationError, compute_distance_correlation
from .sharding import DistanceCorrelationAuditor


def _load_json(path: str) -> Any:
    if path == "-":
        return json.loads(sys.stdin.read())
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _compute_job(job: dict[str, Any], threads: int, backend: str) -> dict[str, Any]:
    if "shards" in job:
        auditor = DistanceCorrelationAuditor(
            x_dimension=job.get("x_dimension"),
            y_dimension=job.get("y_dimension"),
            threads=threads if threads is not None else int(job.get("threads", 0)),
            backend=backend if backend != "auto" else str(job.get("backend", "auto")),
            duplicate_id_policy=str(job.get("duplicate_id_policy", "keep")),
        )
        auditor.add_shards(job["shards"])
        result = auditor.finish()
    else:
        result = compute_distance_correlation(
            job["x"],
            job["y"],
            sample_ids=job.get("sample_ids", job.get("ids")),
            x_dimension=job.get("x_dimension"),
            y_dimension=job.get("y_dimension"),
            threads=threads if threads is not None else int(job.get("threads", 0)),
            backend=backend,
        )
    return result.to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dcor_audit", description="Rotation-invariant distance correlation audit")
    subparsers = parser.add_subparsers(dest="command")

    compute = subparsers.add_parser("compute", help="compute one JSON job")
    compute.add_argument("--input", "-i", required=True, help="JSON file or '-' for stdin")
    compute.add_argument("--output", "-o", help="write JSON report here; default stdout")
    compute.add_argument("--threads", type=int, default=0)
    compute.add_argument("--backend", choices=("auto", "native", "python"), default="auto")

    benchmark = subparsers.add_parser("benchmark", help="run throughput and workspace benchmark")
    benchmark.add_argument("--n", type=int, default=2048)
    benchmark.add_argument("--x-dim", type=int, default=16)
    benchmark.add_argument("--y-dim", type=int, default=8)
    benchmark.add_argument("--repeats", type=int, default=7)
    benchmark.add_argument("--threads", type=int, default=1)
    benchmark.add_argument("--json-out", default="artifacts/benchmark-report.json")
    benchmark.add_argument("--check", action="store_true")

    verify = subparsers.add_parser("verify", help="run the full acceptance suite")
    verify.add_argument("--report", default="artifacts/acceptance-report.json")
    verify.add_argument("--quick", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "benchmark":
        from .benchmark import main as benchmark_main
        return benchmark_main([
            "--n", str(args.n), "--x-dim", str(args.x_dim), "--y-dim", str(args.y_dim),
            "--repeats", str(args.repeats), "--threads", str(args.threads),
            "--json-out", args.json_out,
        ] + (["--check"] if args.check else []))

    if args.command == "verify":
        from .verification import run_acceptance
        report = run_acceptance(quick=args.quick)
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"passed": report["passed"], "check_count": report["check_count"], "report": str(path)}, ensure_ascii=False))
        return 0 if report["passed"] else 1

    if args.command != "compute":
        parser.print_help()
        return 2

    try:
        job = _load_json(args.input)
        if not isinstance(job, dict):
            raise DcorValidationError("job JSON must be an object")
        report = _compute_job(job, args.threads, args.backend)
        output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    except DcorValidationError as exc:
        error_report = {
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "first_inconsistent_sample": exc.first_inconsistent_sample,
        }
        print(json.dumps(error_report, ensure_ascii=False, indent=2), file=sys.stdout)
        return 2

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
