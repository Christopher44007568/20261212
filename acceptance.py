from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from minv_sqrt import (
    BlockAssembler,
    BlockConflictError,
    DomainState,
    MissingTailError,
    matrix_inverse_sqrt,
)
from minv_sqrt.benchmark import run_benchmark
from minv_sqrt.reference import high_precision_inverse_sqrt, high_precision_solve, scaled_max_error


def spd(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    return factor @ factor.T + np.eye(n)


def check(name: str, function) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        detail = function()
        return {
            "name": name,
            "passed": True,
            "detail": detail or "",
            "seconds": time.perf_counter() - started,
        }
    except Exception as error:  # noqa: BLE001
        return {
            "name": name,
            "passed": False,
            "detail": f"{type(error).__name__}: {error}",
            "seconds": time.perf_counter() - started,
        }


def main() -> int:
    checks: list[dict[str, Any]] = []

    def accuracy() -> str:
        matrix = spd(5, 201)
        upstream = np.random.default_rng(202).normal(size=(5, 5))
        result = matrix_inverse_sqrt(matrix, upstream=upstream)
        reference = high_precision_solve(matrix, upstream=upstream, dps=100)
        errors = {
            "transform": scaled_max_error(result.transform.data, reference["transform"]),
            "gradient": scaled_max_error(result.gradient.data, reference["gradient"]),
            "reconstruction": float(result.reconstruction_error),
        }
        assert max(errors.values()) < 1e-10, errors
        return json.dumps(errors)

    checks.append(check("SPD transform, reconstruction, and upstream gradient", accuracy))

    def near_singular() -> str:
        rng = np.random.default_rng(203)
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        matrix = q @ np.diag([1.0, 1e-4, 1e-8, 1e-12]) @ q.T
        matrix = 0.5 * (matrix + matrix.T)
        result = matrix_inverse_sqrt(matrix)
        reference = high_precision_inverse_sqrt(matrix, dps=120)
        error = scaled_max_error(result.transform.data, reference["transform"])
        assert error < 1e-6
        assert result.eigen_state.min_positive_eigenvalue < 2e-12
        return f"max_error={error:.3e}"

    checks.append(check("near-singular dense direction retained", near_singular))

    def dynamic_range() -> str:
        rng = np.random.default_rng(204)
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        matrix = q @ np.diag(np.geomspace(1e-6, 1e6, 4)) @ q.T
        matrix = 0.5 * (matrix + matrix.T)
        result = matrix_inverse_sqrt(matrix)
        reference = high_precision_inverse_sqrt(matrix, dps=100)
        error = scaled_max_error(result.transform.data, reference["transform"])
        assert error < 1e-6
        return f"max_error={error:.3e}"

    checks.append(check("extreme dynamic range", dynamic_range))

    def extreme_scale() -> str:
        base = spd(3, 205)
        detail = {}
        for scale in (1e-100, 1e100):
            matrix = base * scale
            result = matrix_inverse_sqrt(matrix)
            reference = high_precision_inverse_sqrt(matrix, dps=100)
            error = scaled_max_error(result.transform.data, reference["transform"])
            assert error < 1e-6
            detail[str(scale)] = error
        return json.dumps(detail)

    checks.append(check("extreme positive scale", extreme_scale))

    def policies() -> str:
        indefinite = np.diag([1.0, -1.0])
        strict = matrix_inverse_sqrt(indefinite, policy="strict")
        assert strict.state == DomainState.INDEFINITE and not strict.ok
        regularized = matrix_inverse_sqrt(indefinite, policy="clamp")
        assert regularized.ok and np.all(np.linalg.eigvalsh(regularized.transform.data) > 0)
        singular = np.array([[1.0, 1.0], [1.0, 1.0]])
        pseudo = matrix_inverse_sqrt(singular, policy="pseudo")
        assert pseudo.state == DomainState.SINGULAR and pseudo.ok
        return "strict/report, regularize, pseudo"

    checks.append(check("indefinite and singular policies", policies))

    def chunks() -> str:
        matrix = spd(13, 206)
        reference = matrix_inverse_sqrt(matrix)
        first = BlockAssembler(13)
        for start, stop in [(10, 13), (0, 4), (7, 10), (4, 7)]:
            first.add_block(matrix[start:stop], start=start, stop=stop)
        first.add_empty("empty-tail-guard", 13, 13)
        one = first.finalize()
        second = BlockAssembler(13)
        second.add_block(matrix[:5], start=0, stop=5)
        second.add_block(matrix[5:], start=5, stop=13)
        two = second.finalize()
        assert one.matrix_identity == two.matrix_identity == reference.matrix_identity
        assert np.array_equal(one.transform.data, two.transform.data)
        assert one.empty_chunks_retained == ("empty-tail-guard",)
        return "identity stable across order, count, and empty tail"

    checks.append(check("block identity and empty tail", chunks))

    def duplicate() -> str:
        matrix = spd(9, 207)
        assembler = BlockAssembler(9)
        assembler.add_block(matrix[:4], start=0, stop=4, block_id="head")
        assembler.add_block(matrix[:4], start=0, stop=4, block_id="head")
        assembler.add_block(matrix, start=0, stop=9, block_id="full")
        assembler.add_block(matrix, start=0, stop=9, block_id="full-copy")
        result = assembler.finalize()
        assert result.matrix_identity == matrix_inverse_sqrt(matrix).matrix_identity
        assert result.duplicate_deliveries >= 2
        return f"deduplicated={result.duplicate_deliveries}"

    checks.append(check("duplicate deliveries are idempotent", duplicate))

    def tail_errors() -> str:
        matrix = spd(7, 208)
        assembler = BlockAssembler(7)
        assembler.add_block(matrix[:4], start=0, stop=4)
        try:
            assembler.finalize()
        except MissingTailError:
            pass
        else:
            raise AssertionError("missing tail was accepted")
        conflict = BlockAssembler(7)
        conflict.add_block(matrix[:4], start=0, stop=4)
        try:
            conflict.add_block(matrix[:4] + 1.0, start=0, stop=4)
        except BlockConflictError:
            pass
        else:
            raise AssertionError("conflicting block was accepted")
        return "missing tail and conflicting duplicate rejected"

    checks.append(check("failure modes are hard failures", tail_errors))

    def generation() -> str:
        first = spd(8, 209)
        second = spd(8, 210)
        assembler = BlockAssembler(8, generation="g1")
        assembler.add_block(first[:4], start=0, stop=4)
        assembler.add_block(second, start=0, stop=8, generation="g2")
        result = assembler.finalize()
        assert result.matrix_identity == matrix_inverse_sqrt(second).matrix_identity
        assert result.generation == "g2"
        return "new generation cleared old blocks"

    checks.append(check("generation isolation", generation))

    benchmark = run_benchmark(runs=3)
    checks.append(
        {
            "name": "native throughput and workspace",
            "passed": bool(benchmark["summary"]["passed"]),
            "detail": json.dumps(benchmark["summary"]),
            "seconds": sum(run["wall_seconds"] for run in benchmark["runs"]),
        }
    )

    payload = {
        "schema": "misqrt-acceptance/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
    }
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)
    (artifacts / "acceptance-report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (artifacts / "benchmark-report.json").write_text(
        json.dumps(benchmark, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for item in checks:
        print(("PASS " if item["passed"] else "FAIL ") + item["name"] + " :: " + item["detail"])
    print(json.dumps({"passed": payload["passed"], "checks": len(checks)}))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

