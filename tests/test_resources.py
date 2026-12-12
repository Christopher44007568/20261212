from __future__ import annotations

import time

import numpy as np

from minv_sqrt import matrix_inverse_sqrt


def spd_matrix(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    return factor @ factor.T / n + np.eye(n) * n


def test_python_path_meets_throughput_and_memory() -> None:
    matrix = spd_matrix(160, 61)
    matrix_inverse_sqrt(matrix)
    timings = []
    result = None
    for _ in range(3):
        started = time.perf_counter()
        result = matrix_inverse_sqrt(matrix)
        timings.append(time.perf_counter() - started)
    assert result is not None
    assert matrix.size / min(timings) >= 200_000
    assert result.workspace_ratio < 1.5


def test_native_path_meets_throughput_and_memory_when_available() -> None:
    from minv_sqrt.native import native_available

    if not native_available():
        return
    matrix = spd_matrix(160, 62)
    matrix_inverse_sqrt(matrix, native=True)
    timings = []
    result = None
    for _ in range(3):
        started = time.perf_counter()
        result = matrix_inverse_sqrt(matrix, native=True)
        timings.append(time.perf_counter() - started)
    assert result is not None
    assert result.method == "native"
    assert matrix.size / min(timings) >= 200_000
    assert result.workspace_ratio < 1.5
    assert result.output_symmetry_max_abs == 0.0
    assert result.reconstruction_error < 1e-6

