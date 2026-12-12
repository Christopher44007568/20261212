import time

import numpy as np
import pytest

from quantile_regression import quantile_loss_batch, quantile_loss_per_sample, run_benchmark


def test_vectorized_path_is_at_least_1_5x_per_sample_path():
    rng = np.random.default_rng(77)
    n = 30_000
    q = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    targets = rng.normal(size=n)
    predictions = targets[:, None] + rng.normal(size=(n, q.size))

    started = time.perf_counter()
    reference = quantile_loss_per_sample(predictions, targets, q)
    reference_seconds = time.perf_counter() - started

    started = time.perf_counter()
    fast = quantile_loss_batch(predictions, targets, q)
    fast_seconds = time.perf_counter() - started

    assert fast.loss == pytest.approx(reference.loss, abs=1e-15)
    ratio = (n / fast_seconds) / (n / reference_seconds)
    assert ratio >= 1.5, f"throughput ratio only {ratio:.3f}x"


def test_bounded_temporary_workspace_is_below_15_percent():
    report = run_benchmark(samples=50_000, quantile_count=8, rounds=2)
    assert report.scratch_ratio < 0.15
    assert report.estimated_scratch_bytes / report.input_bytes < 0.15


def test_benchmark_gate_passes():
    report = run_benchmark(samples=20_000, quantile_count=4, rounds=2)
    assert report.passed
    assert report.checks["numeric_parity"]
    assert report.checks["throughput_ratio"]
    assert report.checks["scratch_space"]
