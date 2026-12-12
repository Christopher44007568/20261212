"""Command-line entry point: ``python -m tt_reconstruct demo``."""

from __future__ import annotations

import argparse
import array
import json
import random
from pathlib import Path
import sys

from . import Tensor, reconstruct_tt


def demo() -> dict:
    rng = random.Random(5008)
    dims = (4, 7, 1, 5)
    ranks = (1, 3, 2, 2, 1)
    cores = [
        Tensor(
            array.array("d", [
                rng.uniform(-1.5, 1.5)
                for _ in range(ranks[k] * dims[k] * ranks[k + 1])
            ]),
            (ranks[k], dims[k], ranks[k + 1]),
        )
        for k in range(len(dims))
    ]
    result = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
    return result.summary()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tt_reconstruct")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="print a small deterministic reconstruction summary")
    benchmark_parser = subparsers.add_parser("benchmark", help="run the performance benchmark")
    benchmark_parser.add_argument("--runs", type=int, default=5)
    benchmark_parser.add_argument("--output", default="artifacts/benchmark-report.json")
    benchmark_parser.add_argument("--dims", default="100,100,100")
    benchmark_parser.add_argument("--ranks", default="1,6,6,1")
    benchmark_parser.add_argument("--workers", type=int, default=7)
    acceptance_parser = subparsers.add_parser("acceptance", help="run the acceptance suite")

    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    if args.command == "demo":
        print(json.dumps(demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "benchmark":
        sys.path.insert(0, str(root))
        import benchmark

        dims = tuple(int(value) for value in args.dims.split(","))
        ranks = tuple(int(value) for value in args.ranks.split(","))
        report = benchmark.run_benchmark(
            dims, ranks, runs=args.runs, workers=args.workers
        )
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "output": str(path),
            "median_elements_per_second": report["median_elements_per_second_wall"],
            "overall_pass": report["overall_pass"],
        }, ensure_ascii=False, indent=2))
        return 0 if report["overall_pass"] else 1
    if args.command == "acceptance":
        sys.path.insert(0, str(root))
        import acceptance

        return acceptance.main()
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
