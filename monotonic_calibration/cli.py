"""Command-line JSON and JSONL interface for monotonic calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .benchmark import main as benchmark_main
from .pava import MonotonicError, fit_monotonic
from .session import MonotonicCalibrationSession


def _first_key(record: dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in record:
            return record[key]
    return default


def _fit_one_shot(data: dict[str, Any]) -> dict[str, Any]:
    features = _first_key(data, ("features", "x", "scores"))
    targets = _first_key(data, ("targets", "y", "labels", "target"))
    if features is None or targets is None:
        raise MonotonicError("input must contain features/x/scores and targets/y/labels")
    weights = _first_key(data, ("weights", "w", "sample_weights"))
    sources = _first_key(data, ("weight_sources", "sources", "source_ids"))
    queries = _first_key(data, ("queries", "query_features", "predict_at"))
    fit = fit_monotonic(
        features,
        targets,
        weights,
        weight_sources=sources,
        queries=queries,
        merge_equal=bool(data.get("merge_equal", True)),
        sort_features=bool(data.get("sort_features", True)),
        query_boundary=str(data.get("query_boundary", "left")),
        out_of_bounds=str(data.get("out_of_bounds", "clip")),
    )
    return fit.to_dict()


def _fit_chunks(data: dict[str, Any]) -> dict[str, Any]:
    chunks = data.get("chunks")
    if not isinstance(chunks, list):
        raise MonotonicError("chunks must be a list of batch records")

    checkpoint_data = data.get("checkpoint")
    if checkpoint_data is not None:
        session = MonotonicCalibrationSession.from_checkpoint(checkpoint_data)
    else:
        session = MonotonicCalibrationSession(
            job_id=data.get("job_id"),
            merge_equal=bool(data.get("merge_equal", True)),
        )

    checkpoint_after = data.get("checkpoint_after_chunks")
    checkpoint_path = data.get("checkpoint_path")
    reports: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise MonotonicError(f"chunk {index} must be an object")
        report = session.add_batch(
            _first_key(chunk, ("features", "x", "scores")),
            _first_key(chunk, ("targets", "y", "labels", "target")),
            _first_key(chunk, ("weights", "w", "sample_weights")),
            source_id=chunk.get("source_id", f"chunk-{index:04d}"),
            source_ids=_first_key(chunk, ("weight_sources", "sources", "source_ids")),
            batch_id=chunk.get("batch_id", f"chunk-{index:04d}"),
        )
        reports.append(report)
        if checkpoint_after is not None and index + 1 == int(checkpoint_after):
            checkpoint = session.checkpoint(reason="cli-checkpoint")
            if checkpoint_path:
                Path(checkpoint_path).write_text(
                    json.dumps(checkpoint, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    fit = session.finish(
        queries=_first_key(data, ("queries", "query_features", "predict_at")),
        query_boundary=str(data.get("query_boundary", "left")),
        out_of_bounds=str(data.get("out_of_bounds", "clip")),
    )
    result = fit.to_dict()
    result["batch_reports"] = reports
    return result


def _run_json_file(input_path: Path, output_path: Path | None) -> int:
    text = input_path.read_text(encoding="utf-8")
    if input_path.suffix.lower() == ".jsonl":
        session = MonotonicCalibrationSession()
        reports = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            reports.append(
                session.add_batch(
                    _first_key(record, ("features", "x", "scores")),
                    _first_key(record, ("targets", "y", "labels")),
                    _first_key(record, ("weights", "w")),
                    source_id=record.get("source_id", f"jsonl-{line_number:04d}"),
                    source_ids=_first_key(
                        record, ("weight_sources", "sources", "source_ids")
                    ),
                    batch_id=record.get("batch_id", f"jsonl-{line_number:04d}"),
                )
            )
        result = session.finish().to_dict()
        result["batch_reports"] = reports
    else:
        data = json.loads(text)
        result = _fit_chunks(data) if isinstance(data, dict) and "chunks" in data else _fit_one_shot(data)

    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if output_path is None:
        print(rendered)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m monotonic_calibration",
        description="Weighted monotonic calibration regression with recovery.",
    )
    subparsers = parser.add_subparsers(dest="command")

    fit_parser = subparsers.add_parser("fit", help="Fit JSON or JSONL input")
    fit_parser.add_argument("--input", "-i", required=True, type=Path)
    fit_parser.add_argument("--output", "-o", type=Path)

    bench_parser = subparsers.add_parser("benchmark", help="Run throughput benchmark")
    bench_parser.add_argument("--n", type=int, default=1_000_000)
    bench_parser.add_argument("--rounds", type=int, default=3)
    bench_parser.add_argument("--chunks", type=int, default=100)
    bench_parser.add_argument(
        "--output", type=Path, default=Path("artifacts/benchmark-report.json")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            return _run_json_file(args.input, args.output)
        if args.command == "benchmark":
            return benchmark_main(
                ["--n", str(args.n), "--rounds", str(args.rounds),
                 "--chunks", str(args.chunks), "--output", str(args.output)]
            )
        parser.print_help()
        return 0
    except (MonotonicError, json.JSONDecodeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
