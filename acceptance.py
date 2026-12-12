#!/usr/bin/env python3
"""Deterministic acceptance checks for uid5-0008 Tensor Train reconstruction."""

from __future__ import annotations

import array
import json
import math
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tt_reconstruct import (  # noqa: E402
    ShardOrderError,
    Tensor,
    __version__,
    contiguous_ranges,
    reconstruct_tt,
    reconstruct_sharded,
    slice_core_into_fragments,
)
from tt_reconstruct.native import NATIVE_AVAILABLE  # noqa: E402
from tt_reconstruct.reference import decimal_reference  # noqa: E402
import benchmark  # noqa: E402

ACCURACY_LIMIT = 1e-6
THROUGHPUT_LIMIT = 1_000_000.0
AUX_SPACE_LIMIT = 0.30


class AcceptanceRunner:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.started = time.perf_counter()

    def check(self, name: str, condition: bool, details: dict[str, Any] | None = None) -> bool:
        record = {
            "name": name,
            "passed": bool(condition),
            "details": details or {},
        }
        self.checks.append(record)
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}")
        if details:
            for key, value in details.items():
                if isinstance(value, float):
                    print(f"    {key}: {value:.12g}")
                else:
                    print(f"    {key}: {value}")
        return bool(condition)

    def section(self, title: str) -> None:
        print(f"\n== {title} ==")

    def run_unit_tests(self) -> None:
        self.section("Unit regression suite")
        report_path = ROOT / "artifacts" / "test-report.txt"
        report_path.parent.mkdir(exist_ok=True)
        process = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=120,
        )
        report_path.write_text(process.stdout + process.stderr, encoding="utf-8")
        self.check(
            "unittest discover tests/",
            process.returncode == 0,
            {"returncode": process.returncode, "report": str(report_path)},
        )

    def parity_shuffled_nondivisible(self) -> None:
        self.section("Decimal parity: non-divisible tail and multi-node shuffle")
        dims = (4, 7, 1, 5)
        ranks = (1, 3, 2, 2, 1)
        rng = random.Random(5008)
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
        split_specs = [
            ("workers", 3),
            ("chunk", 3),
            ("workers", 3),
            ("chunk", 2),
        ]
        fragments = []
        for k, core in enumerate(cores):
            kind, parameter = split_specs[k]
            if kind == "workers":
                ranges = contiguous_ranges(dims[k], workers=parameter)
            else:
                ranges = contiguous_ranges(dims[k], chunk_size=parameter)
            fragments.extend(slice_core_into_fragments(
                core,
                ranges,
                core_id=f"train-core-{k}",
                dimension_index=k,
                node_ids=[f"node-{node:02d}" for node in range(4)],
            ))
        rng.shuffle(fragments)
        rng.shuffle(fragments)

        result = reconstruct_train_tensor_entry(
            fragments, dims, ranks, nan_policy="propagate"
        )
        ref_output, ref_gradients = decimal_reference(dims, ranks, cores)
        output_error = max(abs(a - b) for a, b in zip(result.tensor.data, ref_output))
        gradient_errors = [
            max(abs(a - b) for a, b in zip(gradient.tensor.data, expected))
            for gradient, expected in zip(result.gradients, ref_gradients)
        ]
        gradient_error = max(gradient_errors)

        identity_ok = (
            result.order.canonical_dimension_order == [0, 1, 2, 3]
            and [identity.dimension_range for identity in result.identities]
            == [(0, d) for d in dims]
            and [identity.shape[1] for identity in result.identities] == list(dims)
            and all(identity.ordered_fragment_ids for identity in result.identities)
            and result.order.singleton_dimensions == [2]
            and result.order.empty_fragments_retained >= 2
        )
        dense = reconstruct_tt(cores, dims, ranks, nan_policy="propagate")
        assembly_exact = max(
            abs(a - b) for a, b in zip(result.tensor.data, dense.tensor.data)
        )
        self.check(
            "shuffled reconstruction within 1e-6 of high-precision reference",
            output_error < ACCURACY_LIMIT and gradient_error < ACCURACY_LIMIT,
            {"max_output_abs_error": output_error,
             "max_gradient_abs_error": gradient_error,
             f"limit": ACCURACY_LIMIT},
        )
        self.check(
            "canonical identities, ranges, singleton and empty shards preserved",
            identity_ok,
            {"order": result.order.canonical_dimension_order,
             "singletons": result.order.singleton_dimensions,
             "empty_fragments": result.order.empty_fragments_retained,
             "fragment_order": result.order.fragment_order},
        )
        self.check(
            "range-ordered assembly is bit-exact versus dense cores",
            assembly_exact == 0.0,
            {"max_abs_diff": assembly_exact},
        )

    def edge_dimensions_and_low_rank(self) -> None:
        self.section("Zero length, singleton, tail, and low-rank fragments")
        dims = (2, 0, 1, 4)
        ranks = (1, 2, 2, 1, 1)
        cores = [
            Tensor(array.array("d", [1.0, 2.0, 3.0, 4.0]), (1, 2, 2)),
            Tensor(array.array("d"), (2, 0, 2)),
            Tensor(array.array("d", [7.0, 8.0]), (2, 1, 1)),
            Tensor(array.array("d", [1.0, 2.0, 3.0, 4.0]), (1, 4, 1)),
        ]
        zero_result = reconstruct_tt(cores, dims, ranks)
        zero_ok = (
            zero_result.tensor.shape == dims and zero_result.tensor.size == 0
            and [g.tensor.shape for g in zero_result.gradients]
            == [(1, 2, 2), (2, 0, 2), (2, 1, 1), (1, 4, 1)]
            and zero_result.identities[1].dimension_range == (0, 0)
            and zero_result.identities[2].shape[1] == 1
        )
        self.check("zero dimension and singleton index survive", zero_ok, {
            "tensor_shape": list(zero_result.tensor.shape),
            "gradient_shapes": [list(g.tensor.shape) for g in zero_result.gradients],
        })

        low_dims = (9, 9, 9)
        low_ranks = (1, 1, 1, 1)
        rng = random.Random(5009)
        low_cores = [
            Tensor(array.array("d", [rng.uniform(-0.5, 0.5) for _ in range(d)]),
                   (1, d, 1))
            for d in low_dims
        ]
        native_result = reconstruct_tt(low_cores, low_dims, low_ranks)
        python_result = reconstruct_tt(
            low_cores, low_dims, low_ranks, use_native=False
        )
        ref_output, ref_gradients = decimal_reference(
            low_dims, low_ranks, low_cores, precision=50
        )
        low_error = max(abs(a - b) for a, b in zip(native_result.tensor.data, ref_output))
        fallback_error = max(
            abs(a - b) for a, b in zip(native_result.tensor.data, python_result.tensor.data)
        )
        self.check("rank-one TT matches reference and Python fallback",
                   low_error < ACCURACY_LIMIT and fallback_error < 1e-10,
                   {"max_reference_error": low_error,
                    "max_fallback_error": fallback_error})

    def amplitude_and_nan(self) -> None:
        self.section("Anomalous amplitude and non-finite isolation")
        dims = (3, 4, 2)
        ranks = (1, 2, 2, 1)
        rng = random.Random(5010)
        scale = 1e9
        huge_cores = [
            Tensor(array.array("d", [
                rng.uniform(-scale, scale)
                for _ in range(ranks[k] * dims[k] * ranks[k + 1])
            ]), (ranks[k], dims[k], ranks[k + 1]))
            for k in range(3)
        ]
        huge_result = reconstruct_tt(huge_cores, dims, ranks, nan_policy="propagate")
        ref_output, ref_gradients = decimal_reference(
            dims, ranks, huge_cores, precision=90
        )
        output_scale = max(abs(value) for value in ref_output) or 1.0
        output_relative_error = max(
            abs(a - b) for a, b in zip(huge_result.tensor.data, ref_output)
        ) / output_scale
        gradient_relative_errors = []
        for actual, expected in zip(huge_result.gradients, ref_gradients):
            scale_value = max(abs(value) for value in expected) or 1.0
            gradient_relative_errors.append(
                max(abs(a - b) for a, b in zip(actual.tensor.data, expected)) / scale_value
            )
        self.check("large finite amplitudes remain within 1e-6 relative error",
                   output_relative_error < ACCURACY_LIMIT
                   and max(gradient_relative_errors) < ACCURACY_LIMIT,
                   {"output_relative_error": output_relative_error,
                    "max_gradient_relative_error": max(gradient_relative_errors),
                    "output_scale": output_scale})

        normal_cores = [
            Tensor(array.array("d", [rng.uniform(-1, 1)
                                    for _ in range(ranks[k] * dims[k] * ranks[k + 1])]),
                   (ranks[k], dims[k], ranks[k + 1]))
            for k in range(3)
        ]
        fragments = []
        for k, core in enumerate(normal_cores):
            fragments.extend(slice_core_into_fragments(
                core, contiguous_ranges(dims[k], workers=3),
                core_id=f"nan-case-core-{k}", dimension_index=k,
                node_ids=["node-a", "node-b", "node-c"],
            ))
        fragments[4].data.data[0] = float("nan")
        isolated = reconstruct_sharded(
            fragments, dimensions=dims, ranks=ranks, nan_policy="isolate"
        )
        all_other_cores_finite = all(
            report.finite_report["finite"]
            for index, report in enumerate(isolated.cores)
            if index != fragments[4].dimension_index
        )
        all_math_finite = all(
            math.isfinite(value) for value in isolated.tensor.data
        ) and all(
            math.isfinite(value) for gradient in isolated.gradients
            for value in gradient.tensor.data
        )
        bad_core = isolated.cores[fragments[4].dimension_index]
        self.check("NaN in one shard is quarantined without polluting other cores",
                   bad_core.finite_report["nan_count"] >= 1
                   and all_other_cores_finite and all_math_finite
                   and isolated.order.ok,
                   {"bad_dimension": fragments[4].dimension_index,
                    "nan_count": bad_core.finite_report["nan_count"],
                    "all_outputs_and_gradients_finite": all_math_finite})

    def invalid_order(self) -> None:
        self.section("Order verification failures")
        fragments = [
            {"fragment_id": "gap-a", "data": [1.0, 2.0], "shape": (1, 2, 1),
             "start": 0, "end": 2, "dimension_index": 0, "core_id": "c"},
            {"fragment_id": "gap-b", "data": [4.0, 5.0], "shape": (1, 2, 1),
             "start": 3, "end": 5, "dimension_index": 0, "core_id": "c"},
        ]
        try:
            reconstruct_sharded(fragments, dimensions=(5,), ranks=(1, 1))
        except ShardOrderError:
            self.check("gap/tail omission raises ShardOrderError", True)
        else:
            self.check("gap/tail omission raises ShardOrderError", False)

    def performance_and_space(self) -> dict[str, Any]:
        self.section("Throughput and auxiliary space")
        report = benchmark.run_benchmark(runs=3)
        benchmark_path = ROOT / "artifacts" / "benchmark-report.json"
        benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        benchmark_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.check(
            "median end-to-end throughput >= 1,000,000 elements/s",
            report["median_elements_per_second_wall"] >= THROUGHPUT_LIMIT,
            {"median_elements_per_second": report["median_elements_per_second_wall"],
             "best_elements_per_second": report["best_elements_per_second_wall"],
             f"limit": THROUGHPUT_LIMIT},
        )
        self.check(
            "auxiliary workspace < 30% of output bytes",
            report["auxiliary_ratio"] < AUX_SPACE_LIMIT,
            {"auxiliary_ratio": report["auxiliary_ratio"],
             "output_bytes": report["output_bytes"],
             "auxiliary_bytes": report["auxiliary_bytes"],
             f"limit": AUX_SPACE_LIMIT},
        )
        self.check(
            "benchmark sharded reconstruction matches dense assembly",
            report["sharded_vs_dense_max_abs_diff"] < ACCURACY_LIMIT,
            {"max_abs_diff": report["sharded_vs_dense_max_abs_diff"]},
        )
        return report

    def write_report(self, benchmark_report: dict[str, Any]) -> Path:
        passed = all(check["passed"] for check in self.checks)
        report = {
            "uid": "5-0008",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "success": passed,
            "version": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "native_kernel": NATIVE_AVAILABLE,
            "limits": {
                "accuracy_abs_or_relative": ACCURACY_LIMIT,
                "throughput_elements_per_second": THROUGHPUT_LIMIT,
                "auxiliary_space_ratio": AUX_SPACE_LIMIT,
            },
            "elapsed_seconds": time.perf_counter() - self.started,
            "checks": self.checks,
            "benchmark": {
                "median_elements_per_second_wall":
                    benchmark_report["median_elements_per_second_wall"],
                "best_elements_per_second_wall":
                    benchmark_report["best_elements_per_second_wall"],
                "auxiliary_ratio": benchmark_report["auxiliary_ratio"],
                "overall_pass": benchmark_report["overall_pass"],
                "report_path": str(ROOT / "artifacts" / "benchmark-report.json"),
            },
        }
        path = ROOT / "artifacts" / "acceptance-report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nAcceptance report: {path}")
        print(f"OVERALL: {'PASS' if passed else 'FAIL'} "
              f"({sum(c['passed'] for c in self.checks)}/{len(self.checks)} checks)")
        return path


def reconstruct_train_tensor_entry(*args: Any, **kwargs: Any):
    from tt_reconstruct import reconstruct_train_tensor

    return reconstruct_train_tensor(*args, **kwargs)


def main() -> int:
    runner = AcceptanceRunner()
    benchmark_report: dict[str, Any] = {}
    try:
        runner.run_unit_tests()
        runner.parity_shuffled_nondivisible()
        runner.edge_dimensions_and_low_rank()
        runner.amplitude_and_nan()
        runner.invalid_order()
        benchmark_report = runner.performance_and_space()
    except Exception:
        traceback.print_exc()
        runner.check("acceptance scenario executed without unexpected exception", False,
                     {"exception": traceback.format_exc(limit=3)})
    runner.write_report(benchmark_report or {"median_elements_per_second_wall": 0,
                                            "best_elements_per_second_wall": 0,
                                            "auxiliary_ratio": None,
                                            "overall_pass": False})
    return 0 if all(check["passed"] for check in runner.checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
