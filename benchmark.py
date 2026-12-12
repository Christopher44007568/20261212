"""Command-line benchmark entry point."""

from __future__ import annotations

import argparse
import json

from segmentation_loss.benchmark import run_benchmark, write_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=2_048)
    parser.add_argument("--spatial", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json-out", default="artifacts/benchmark-report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run_benchmark(args.images, args.spatial, args.rounds)
    write_report(report, args.json_out)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.passed or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
