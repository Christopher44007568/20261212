"""Paired throughput and bounded-workspace benchmark."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .core import (
    QuantileLossResult,
    central_high_precision_reference,
    quantile_loss_batch,
    quantile_loss_per_sample,
)

THROUGHPUT_RATIO_GATE = 1.5
SCRATCH_RATIO_GATE = 0.15
NUMERIC_TOLERANCE = 1e-6


@dataclass
class BenchmarkReport:
    samples: int
    quantile_count: int
    rounds: int
    seed: int
    fast_median_seconds: float
    reference_median_seconds: float
    fast_median_samples_per_second: float
    reference_median_samples_per_second: float
    throughput_ratio: float
    time_speedup: float
    input_bytes: int
    estimated_scratch_bytes: int
    scratch_ratio: float
    max_absolute_loss_error: float
    max_absolute_term_error: float
    max_absolute_gradient_error: float
    direction_mismatches: int
    update_id_mismatches: int
    thresholds: dict[str, float]
    passed: bool
    checks: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_benchmark_data(
    samples: int = 100_000,
    quantile_count: int = 8,
    seed: int = 20261212,
) -> tuple[Any, Any, Any]:
    """Create deterministic data with ordinary and adversarial boundary rows."""
    import numpy as np

    rng = np.random.default_rng(seed)
    quantiles = np.asarray(
        [(j + 1) / (quantile_count + 1) for j in range(quantile_count)],
        dtype=np.float64,
    )
    targets = rng.normal(loc=0.0, scale=10.0, size=samples)
    noise = rng.normal(loc=0.0, scale=2.0, size=(samples, quantile_count))
    predictions = targets[:, None] + noise

    # Put exact-zero and near-zero residuals in the final tail rows.  The
    # benchmark therefore exercises the same boundary path as acceptance.
    special_count = min(16, samples)
    for offset in range(special_count):
        row = samples - special_count + offset
        if offset % 4 == 0:
            predictions[row, :] = targets[row]
        elif offset % 4 == 1:
            predictions[row, :] = targets[row] + np.nextafter(
                0.0, 1.0, dtype=np.float64
            )
        elif offset % 4 == 2:
            predictions[row, :] = targets[row] - 1e-12
        else:
            predictions[row, :] = targets[row] + 1e-12

    return predictions, targets, quantiles


def _compare_results(fast: QuantileLossResult, reference: QuantileLossResult) -> dict[str, Any]:
    import numpy as np

    max_loss_error = abs(fast.loss - reference.loss)
    max_term_error = float(
        np.max(np.abs(fast.loss_terms - reference.loss_terms))
    )
    max_gradient_error = float(
        np.max(np.abs(fast.gradients - reference.gradients))
    )
    direction_mismatches = int(
        np.count_nonzero(fast.direction_states != reference.direction_states)
    )
    update_id_mismatches = int(
        np.count_nonzero(fast.update_ids != reference.update_ids)
    )
    return {
        "max_absolute_loss_error": float(max_loss_error),
        "max_absolute_term_error": max_term_error,
        "max_absolute_gradient_error": max_gradient_error,
        "direction_mismatches": direction_mismatches,
        "update_id_mismatches": update_id_mismatches,
    }


def run_benchmark(
    samples: int = 100_000,
    quantile_count: int = 8,
    rounds: int = 5,
    seed: int = 20261212,
    json_out: str | Path | None = None,
    check: bool = False,
) -> BenchmarkReport:
    if samples < 1 or quantile_count < 1 or rounds < 1:
        raise ValueError("samples, quantile_count and rounds must be positive")

    predictions, targets, quantiles = make_benchmark_data(
        samples, quantile_count, seed
    )

    fast_warm = quantile_loss_batch(
        predictions, targets, quantiles, boundary_policy="zero"
    )
    reference = quantile_loss_per_sample(
        predictions, targets, quantiles, boundary_policy="zero"
    )
    comparison = _compare_results(fast_warm, reference)

    # A small Decimal check on the adversarial tail confirms the float kernel
    # remains within the requested high-precision tolerance.
    tail_size = min(64, samples)
    high_precision = central_high_precision_reference(
        predictions[-tail_size:],
        targets[-tail_size:],
        quantiles,
        boundary_policy="zero",
    )
    tail_fast = quantile_loss_batch(
        predictions[-tail_size:],
        targets[-tail_size:],
        quantiles,
        boundary_policy="zero",
    )
    high_precision_error = max(
        abs(tail_fast.loss - high_precision.loss),
        float(np_max_abs(tail_fast.loss_terms - high_precision.loss_terms)),
        float(np_max_abs(tail_fast.gradients - high_precision.gradients)),
    )
    comparison["high_precision_tail_error"] = float(high_precision_error)

    fast_times: list[float] = []
    reference_times: list[float] = []
    for round_index in range(rounds):
        if round_index % 2 == 0:
            started = time.perf_counter()
            quantile_loss_per_sample(predictions, targets, quantiles)
            reference_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            quantile_loss_batch(predictions, targets, quantiles)
            fast_times.append(time.perf_counter() - started)
        else:
            started = time.perf_counter()
            quantile_loss_batch(predictions, targets, quantiles)
            fast_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            quantile_loss_per_sample(predictions, targets, quantiles)
            reference_times.append(time.perf_counter() - started)

    fast_median = statistics.median(fast_times)
    reference_median = statistics.median(reference_times)
    fast_rate = samples / fast_median
    reference_rate = samples / reference_median
    throughput_ratio = fast_rate / reference_rate
    time_speedup = reference_median / fast_median
    scratch_ratio = (
        fast_warm.estimated_scratch_bytes / fast_warm.input_bytes
        if fast_warm.input_bytes
        else 0.0
    )

    numeric_passed = (
        comparison["max_absolute_loss_error"] < NUMERIC_TOLERANCE
        and comparison["max_absolute_term_error"] < NUMERIC_TOLERANCE
        and comparison["max_absolute_gradient_error"] < NUMERIC_TOLERANCE
        and comparison["high_precision_tail_error"] < NUMERIC_TOLERANCE
        and comparison["direction_mismatches"] == 0
        and comparison["update_id_mismatches"] == 0
    )
    throughput_passed = throughput_ratio >= THROUGHPUT_RATIO_GATE
    memory_passed = scratch_ratio < SCRATCH_RATIO_GATE
    passed = numeric_passed and throughput_passed and memory_passed

    report = BenchmarkReport(
        samples=samples,
        quantile_count=quantile_count,
        rounds=rounds,
        seed=seed,
        fast_median_seconds=fast_median,
        reference_median_seconds=reference_median,
        fast_median_samples_per_second=fast_rate,
        reference_median_samples_per_second=reference_rate,
        throughput_ratio=throughput_ratio,
        time_speedup=time_speedup,
        input_bytes=fast_warm.input_bytes,
        estimated_scratch_bytes=fast_warm.estimated_scratch_bytes,
        scratch_ratio=scratch_ratio,
        max_absolute_loss_error=comparison["max_absolute_loss_error"],
        max_absolute_term_error=comparison["max_absolute_term_error"],
        max_absolute_gradient_error=comparison["max_absolute_gradient_error"],
        direction_mismatches=comparison["direction_mismatches"],
        update_id_mismatches=comparison["update_id_mismatches"],
        thresholds={
            "throughput_ratio": THROUGHPUT_RATIO_GATE,
            "scratch_ratio": SCRATCH_RATIO_GATE,
            "absolute_error": NUMERIC_TOLERANCE,
        },
        passed=passed,
        checks={
            "numeric_parity": numeric_passed,
            "throughput_ratio": throughput_passed,
            "scratch_space": memory_passed,
            "high_precision_tail": high_precision_error < NUMERIC_TOLERANCE,
        },
    )

    if json_out is not None:
        output_path = Path(json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        payload["comparison"] = comparison
        payload["timing_rounds"] = {
            "fast_seconds": fast_times,
            "reference_seconds": reference_times,
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return report


def np_max_abs(array: Any) -> float:
    import numpy as np

    return float(np.max(np.abs(array))) if array.size else 0.0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Quantile loss benchmark")
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--quantiles", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    report = run_benchmark(
        samples=args.samples,
        quantile_count=args.quantiles,
        rounds=args.rounds,
        seed=args.seed,
        json_out=args.json_out,
        check=args.check,
    )
    print(
        "fast median: "
        f"{report.fast_median_seconds * 1000:.2f} ms "
        f"({report.fast_median_samples_per_second:,.0f} samples/s)"
    )
    print(
        "per-sample median: "
        f"{report.reference_median_seconds * 1000:.2f} ms "
        f"({report.reference_median_samples_per_second:,.0f} samples/s)"
    )
    print(f"throughput ratio: {report.throughput_ratio:.3f}x (gate >= 1.5x)")
    print(
        "scratch ratio: "
        f"{report.scratch_ratio * 100:.3f}% "
        f"({report.estimated_scratch_bytes} / {report.input_bytes} bytes, gate < 15%)"
    )
    print(
        "max errors: loss "
        f"{report.max_absolute_loss_error:.3e}, terms "
        f"{report.max_absolute_term_error:.3e}, gradients "
        f"{report.max_absolute_gradient_error:.3e}"
    )
    print("RESULT:", "PASS" if report.passed else "FAIL")
    if args.check and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
