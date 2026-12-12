"""End-to-end acceptance checks for the distance-correlation component."""

from __future__ import annotations
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .benchmark import run_benchmark
from .core import compute_distance_correlation
from .errors import DimensionMismatchError, DcorValidationError
from .invariants import first_row_mismatch, run_invariant_suite
from .reference import reference_distance_correlation
from .sharding import DistanceCorrelationAuditor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class AcceptanceRunner:
    def __init__(self, quick: bool = False) -> None:
        self.quick = quick
        self.checks: list[dict[str, Any]] = []
        self.started = time.perf_counter()

    def check(self, name: str, func: Callable[[], Any]) -> None:
        started = time.perf_counter()
        try:
            detail = func()
            if detail is None:
                record: dict[str, Any] = {"name": name, "passed": True}
            elif isinstance(detail, dict):
                record = {"name": name, "passed": bool(detail.get("passed", True)), **detail}
                record.pop("passed", None)
                record = {"name": name, "passed": bool(detail.get("passed", True)), **detail}
            else:
                record = {"name": name, "passed": True, "detail": detail}
        except Exception as exc:  # noqa: BLE001 - acceptance report must collect all failures
            record = {
                "name": name,
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            }
        record["duration_seconds"] = time.perf_counter() - started
        self.checks.append(record)

    def expect(self, condition: bool, **detail: Any) -> dict[str, Any]:
        if not condition:
            raise AssertionError(json.dumps(detail, ensure_ascii=False, default=str))
        return {"passed": True, **detail}

    def extend_invariant_checks(self, report: dict[str, Any], prefix: str) -> None:
        for check in report["checks"]:
            self.checks.append({
                "name": f"{prefix}:{check['name']}",
                "passed": check["passed"],
                "expected": check.get("expected"),
                "actual": check.get("actual"),
                "absolute_error": check.get("absolute_error"),
                "tolerance": check.get("tolerance"),
                "first_inconsistent_sample": check.get("first_inconsistent_sample"),
                "detail": check.get("detail", {}),
            })

    def report(self) -> dict[str, Any]:
        passed = all(check["passed"] for check in self.checks)
        return {
            "schema": "dcor-acceptance-report/v1",
            "passed": passed,
            "check_count": len(self.checks),
            "passed_count": sum(check["passed"] for check in self.checks),
            "failed_count": sum(not check["passed"] for check in self.checks),
            "elapsed_seconds": time.perf_counter() - self.started,
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "project_root": str(PROJECT_ROOT),
            "checks": self.checks,
        }


def _nonlinear_parabola(n: int = 32) -> tuple[list[list[float]], list[list[float]]]:
    values = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    x = [[value, value * value] for value in values]
    y = [[value * value + 0.05 * math.sin(10.0 * value)] for value in values]
    return x, y


def _random_pair(n: int, x_dim: int, y_dim: int, seed: int, nonlinear: bool = False):
    rng = random.Random(seed)
    if nonlinear:
        t = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        x = []
        y = []
        for value in t:
            x_row = [value + 0.1 * rng.gauss(0.0, 1.0), value * value + 0.05 * rng.gauss(0.0, 1.0)]
            x_row.extend(rng.gauss(0.0, 1.0) for _ in range(max(0, x_dim - 2)))
            y_row = [value * value + 0.2 * math.sin(5.0 * value), rng.gauss(0.0, 0.1)]
            y_row.extend(rng.gauss(0.0, 1.0) for _ in range(max(0, y_dim - 2)))
            x.append(x_row[:x_dim] if x_dim >= 2 else [value])
            y.append(y_row[:y_dim] if y_dim >= 2 else [value * value])
        return x, y
    x = [[rng.gauss(0.0, 1.0) for _ in range(x_dim)] for _ in range(n)]
    y = [[rng.gauss(0.0, 1.0) for _ in range(y_dim)] for _ in range(n)]
    return x, y


def run_acceptance(*, quick: bool = False, report_path: Path | str | None = None) -> dict[str, Any]:
    runner = AcceptanceRunner(quick=quick)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    def check_native_build() -> None:
        from .native import LIBRARY_PATH, build_native, load_library

        if not LIBRARY_PATH.exists():
            build_native()
        library = load_library()
        version = library.dcor_native_version()
        runner.expect(LIBRARY_PATH.exists() and version == 1, library=str(LIBRARY_PATH), version=version)

    runner.check("native-kernel-build-and-load", check_native_build)

    def check_empty() -> None:
        result = compute_distance_correlation([], [], threads=1)
        data = result.to_dict()
        runner.expect(
            result.status == "empty"
            and result.valid_sample_count == 0
            and result.distance_correlation == 0.0
            and result.estimable is False
            and result.zero_dependence is True
            and data["dimension_identity"]["identity"] == "x0_y0"
            and result.first_inconsistent_sample is None,
            **data,
        )

    runner.check("empty-sample-contract", check_empty)

    def check_single_and_dimensions() -> None:
        x = [[1.0, 2.0, 3.0]]
        y = [[4.0, 5.0]]
        result = compute_distance_correlation(x, y, threads=1)
        ref = reference_distance_correlation(x, y)
        runner.expect(
            result.status == "insufficient_samples"
            and result.valid_sample_count == 1
            and result.dimension_identity.identity == "x3_y2"
            and result.distance_correlation == 0.0
            and ref["status"] == "insufficient_samples"
            and result.first_inconsistent_sample is None,
            result=result.to_dict(),
            reference_status=ref["status"],
        )

    runner.check("single-sample-and-different-dimensions", check_single_and_dimensions)

    def check_duplicate_constant() -> None:
        x = [[1.5, -2.0], [1.5, -2.0], [1.5, -2.0]]
        y = [[0.0], [1.0], [2.0]]
        result = compute_distance_correlation(x, y, threads=1)
        runner.expect(
            result.status == "x_constant"
            and result.valid_sample_count == 3
            and result.estimable is False
            and result.distance_correlation == 0.0
            and result.zero_dependence is True,
            result=result.to_dict(),
        )

    runner.check("repeated-vectors-constant-side", check_duplicate_constant)

    def check_duplicate_rows_uniform() -> None:
        x, y = _random_pair(12, 3, 2, seed=7001, nonlinear=True)
        base = compute_distance_correlation(x, y, threads=1).distance_correlation
        duplicated_x = [row for row in x for _ in range(2)]
        duplicated_y = [row for row in y for _ in range(2)]
        duplicated = compute_distance_correlation(duplicated_x, duplicated_y, threads=1).distance_correlation
        error = abs(base - duplicated)
        runner.expect(error <= 1e-12, base=base, duplicated=duplicated, absolute_error=error)

    runner.check("uniform-duplicate-rows-preserve-dcor", check_duplicate_rows_uniform)

    def check_perfect_linear() -> None:
        x = [[i + 0.25 * math.sin(i), 2.0 * i - 1.0] for i in range(16)]
        # A common positive scale plus translation preserves all Euclidean
        # distances up to one global factor and therefore gives dcor = 1.
        y = [[3.0 * a + 7.0, 3.0 * b + 4.0] for a, b in x]
        result = compute_distance_correlation(x, y, threads=1)
        runner.expect(abs(result.distance_correlation - 1.0) <= 1e-12, result=result.to_dict())

    runner.check("perfect-affine-distance-correlation-one", check_perfect_linear)

    known_x, known_y = _nonlinear_parabola(32)

    def check_known_nonlinear_reference() -> None:
        result = compute_distance_correlation(known_x, known_y, threads=1)
        ref = reference_distance_correlation(known_x, known_y)
        expected = 0.6767762497638838
        error_reference = abs(result.distance_correlation - float(ref["distance_correlation"]))
        error_known = abs(result.distance_correlation - expected)
        runner.expect(
            error_reference <= 1e-12
            and error_known <= 1e-12
            and 0.6 < result.distance_correlation < 0.8,
            actual=result.distance_correlation,
            reference=ref["distance_correlation"],
            known=expected,
            error_reference=error_reference,
            error_known=error_known,
        )

    runner.check("known-nonlinear-parabola-high-precision", check_known_nonlinear_reference)

    invariant_report = run_invariant_suite(
        known_x,
        known_y,
        tolerance=1e-9 if not quick else 1e-8,
        shard_sizes=(13, 18, 1) if not quick else (16, 16),
        threads=1,
    )
    runner.extend_invariant_checks(invariant_report, "invariant")

    random_cases = [(24, 1, 1, 8101), (28, 2, 3, 8102), (32, 3, 2, 8103), (20, 5, 4, 8104)]
    if quick:
        random_cases = random_cases[:2]

    def make_random_parity(n: int, x_dim: int, y_dim: int, seed: int) -> Callable[[], dict[str, Any]]:
        def check() -> dict[str, Any]:
            x, y = _random_pair(n, x_dim, y_dim, seed)
            result = compute_distance_correlation(x, y, threads=1)
            ref = reference_distance_correlation(x, y)
            error = abs(result.distance_correlation - float(ref["distance_correlation"]))
            squared_error = abs(result.distance_correlation_squared - float(ref["distance_correlation_squared"]))
            rotated_matrix = None
            if x_dim >= 2:
                from .invariants import orthogonal_matrix, rotate_rows

                matrix = orthogonal_matrix(seed + 900, x_dim)
                rotated = compute_distance_correlation(rotate_rows(x, matrix), y, threads=1)
                rotation_error = abs(rotated.distance_correlation - result.distance_correlation)
            else:
                rotation_error = 0.0
            runner.expect(
                error <= 1e-8
                and squared_error <= 1e-8
                and rotation_error <= 1e-10
                and result.dimension_identity.identity == ref["dimension_identity"]["identity"],
                n=n,
                x_dim=x_dim,
                y_dim=y_dim,
                actual=result.distance_correlation,
                reference=ref["distance_correlation"],
                error=error,
                squared_error=squared_error,
                rotation_error=rotation_error,
            )
            return {"actual": result.distance_correlation, "reference": ref["distance_correlation"], "error": error}

        return check

    for n, x_dim, y_dim, seed in random_cases:
        runner.check(f"random-high-precision-parity-n{n}-x{x_dim}-y{y_dim}", make_random_parity(n, x_dim, y_dim, seed))

    def check_shard_tail_and_empty() -> None:
        x, y = _random_pair(37, 4, 3, seed=9101, nonlinear=True)
        whole = compute_distance_correlation(x, y, threads=1).distance_correlation
        shards = [
            {"shard_id": "head", "x": x[:16], "y": y[:16]},
            {"shard_id": "empty", "x": [], "y": [], "x_dimension": 4, "y_dimension": 3},
            {"shard_id": "middle", "x": x[16:36], "y": y[16:36]},
            {"shard_id": "tail-one", "x": x[36:37], "y": y[36:37]},
        ]
        rng = random.Random(9102)
        rng.shuffle(shards)
        auditor = DistanceCorrelationAuditor(threads=1)
        receipts = auditor.add_shards(shards)
        merged = auditor.finish()
        error = abs(merged.distance_correlation - whole)
        sharding = merged.statistics["sharding"]
        empty_ok = set(sharding["empty_shard_ids"]) == {"empty"}
        tail_ok = any(
            receipt["shard_id"] == "tail-one" and receipt["sample_count"] == 1
            for receipt in sharding["shard_receipts"]
        )
        runner.expect(
            error <= 1e-12
            and merged.valid_sample_count == 37
            and sharding["accepted_sample_count"] == 37
            and empty_ok
            and tail_ok,
            whole=whole,
            merged=merged.distance_correlation,
            absolute_error=error,
            sharding=sharding,
            receipts=[receipt.to_dict() for receipt in receipts],
        )

    runner.check("out-of-order-shards-empty-and-single-sample-tail", check_shard_tail_and_empty)

    def check_dimension_conflict() -> None:
        auditor = DistanceCorrelationAuditor(threads=1)
        auditor.add_shard({"shard_id": "a", "x": [[0.0, 1.0]], "y": [[0.0]]})
        try:
            auditor.add_shard({"shard_id": "b", "x": [[0.0, 1.0, 2.0]], "y": [[0.0]]})
        except DimensionMismatchError as exc:
            mismatch = exc.first_inconsistent_sample
            runner.expect(
                mismatch["reason"] == "dimension_identity_conflict"
                and mismatch["actual_identity"] == "x3_y1"
                and mismatch["expected_identity"] == "x2_y1",
                mismatch=mismatch,
            )
            return
        raise AssertionError("dimension conflict was not rejected")

    runner.check("different-shard-dimensions-are-not-merged", check_dimension_conflict)

    def check_row_dimension_first_index() -> None:
        try:
            compute_distance_correlation([[1.0, 2.0], [3.0]], [[1.0], [2.0]])
        except DimensionMismatchError as exc:
            mismatch = exc.first_inconsistent_sample
            runner.expect(mismatch["index"] == 1 and mismatch["side"] == "x", mismatch=mismatch)
            return
        raise AssertionError("ragged X was accepted")

    runner.check("first-inconsistent-row-index", check_row_dimension_first_index)

    def check_first_sample_mismatch_diagnostic() -> None:
        x, y = _random_pair(12, 2, 2, seed=9201)
        corrupted = [list(row) for row in x]
        corrupted[7][0] += 123.456
        mismatch = first_row_mismatch(x, corrupted, tolerance=1e-10)
        runner.expect(
            mismatch is not None and mismatch["index"] == 7 and mismatch["reason"] == "vector_mismatch",
            mismatch=mismatch,
        )
        no_mismatch = first_row_mismatch(x, [list(row) for row in x], tolerance=1e-12)
        runner.expect(no_mismatch is None, no_mismatch=no_mismatch)

    runner.check("first-inconsistent-sample-detection", check_first_sample_mismatch_diagnostic)

    def check_workspace_contract() -> None:
        result = compute_distance_correlation(_random_pair(512, 8, 4, seed=9301)[0], _random_pair(512, 8, 4, seed=9302)[1], threads=1)
        workspace = result.workspace
        runner.expect(
            workspace["distance_matrix_allocated"] is False
            and workspace["distance_matrix_slots"] == 0
            and workspace["kernel_scratch_ratio_to_n_squared"] < 0.25,
            workspace=workspace,
        )

    runner.check("no-distance-matrix-and-workspace-under-25-percent", check_workspace_contract)

    benchmark_report = run_benchmark(
        n=1024 if quick else 2048,
        x_dim=8 if quick else 16,
        y_dim=4 if quick else 8,
        repeats=3 if quick else 7,
        threads=1,
    )
    benchmark_path = ARTIFACTS_DIR / "benchmark-report.json"
    benchmark_path.write_text(json.dumps(benchmark_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    runner.check(
        "performance-300k-pairs-per-second-and-memory-gate",
        lambda: runner.expect(
            benchmark_report["passed_speed_gate"]
            and benchmark_report["passed_workspace_gate"],
            median_pairs_per_second=benchmark_report["kernel"]["median_pairs_per_second"],
            best_pairs_per_second=benchmark_report["kernel"]["best_pairs_per_second"],
            required=benchmark_report["required_pairs_per_second"],
            workspace_ratio=benchmark_report["end_to_end"]["workspace_ratio_to_n_squared"],
            report=str(benchmark_path),
        ),
    )

    def check_cli_compute() -> None:
        job_path = ARTIFACTS_DIR / "cli-smoke-job.json"
        output_path = ARTIFACTS_DIR / "cli-smoke-output.json"
        job = {"x": known_x[:16], "y": known_y[:16], "sample_ids": [f"s{i:02d}" for i in range(16)]}
        job_path.write_text(json.dumps(job), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, "-m", "dcor_audit", "compute", "--input", str(job_path), "--output", str(output_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        runner.expect(completed.returncode == 0, stdout=completed.stdout[-2000:], stderr=completed.stderr[-4000:])
        report = json.loads(output_path.read_text(encoding="utf-8"))
        direct = compute_distance_correlation(job["x"], job["y"], sample_ids=job["sample_ids"])
        runner.expect(
            report["valid_sample_count"] == 16
            and abs(report["distance_correlation"] - direct.distance_correlation) <= 1e-15
            and report["dimension_identity"]["identity"] == "x2_y1",
            report=report,
        )

    runner.check("cli-compute-json-contract", check_cli_compute)

    def check_cli_error() -> None:
        bad_path = ARTIFACTS_DIR / "cli-bad-job.json"
        bad_path.write_text(json.dumps({"x": [[1.0, 2.0], [3.0]], "y": [[1.0], [2.0]]}), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, "-m", "dcor_audit", "compute", "--input", str(bad_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        payload = json.loads(completed.stdout)
        runner.expect(
            completed.returncode == 2
            and payload["ok"] is False
            and payload["first_inconsistent_sample"]["index"] == 1,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    runner.check("cli-validation-error-json", check_cli_error)

    report = runner.report()
    report["benchmark_summary"] = {
        "n": benchmark_report["config"]["n"],
        "x_dimension": benchmark_report["config"]["x_dimension"],
        "y_dimension": benchmark_report["config"]["y_dimension"],
        "kernel_median_pairs_per_second": benchmark_report["kernel"]["median_pairs_per_second"],
        "kernel_best_pairs_per_second": benchmark_report["kernel"]["best_pairs_per_second"],
        "end_to_end_median_pairs_per_second": benchmark_report["end_to_end"]["median_pairs_per_second"],
        "workspace_ratio": benchmark_report["end_to_end"]["workspace_ratio_to_n_squared"],
        "passed": benchmark_report["passed"],
        "benchmark_report": str(benchmark_path),
    }
    report_path = Path(report_path or (ARTIFACTS_DIR / "acceptance-report.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
