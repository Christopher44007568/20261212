"""Public computation engine for matrix inverse square roots."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .errors import MisqrtError, NonPositiveDefiniteError
from .numerics import (
    as_square_matrix,
    backward_from_decomposition,
    build_transform,
    classify_eigenvalues,
    decompose_symmetric,
    inverse_sqrt_weights,
    matrix_identity,
    metrics_for_residual,
    normalize_policy,
    reconstruction_from_inverse,
    reconstruction_residual,
    symmetrize,
)
from .types import DomainState, EigenState, ErrorMetric, Matrix, Policy, TransformResult


def _resolve_upstream(
    upstream: Any = None,
    kwargs: dict[str, Any] | None = None,
) -> Any:
    kwargs = kwargs or {}
    for key in ("grad_output", "upstream_gradient", "gradient", "grad"):
        if key in kwargs and kwargs[key] is not None:
            if upstream is not None:
                raise MisqrtError("upstream gradient was supplied more than once")
            return kwargs.pop(key)
    return upstream


def _invalid_transform_result(
    a: np.ndarray,
    values: np.ndarray,
    vectors: np.ndarray,
    classes: dict[str, Any],
    *,
    upstream_matrix: Matrix | None,
    input_asymmetry: float,
    input_asymmetry_relative: float,
    policy: Policy,
    generation: Any,
    matrix_id: str,
    wall_seconds: float,
    method: str,
) -> TransformResult:
    n = a.shape[0]
    nan = np.full((n, n), np.nan, dtype=np.float64)
    nan_metric = metrics_for_residual(nan, float(np.linalg.norm(a)))
    nan_metric.max_abs = float("nan")
    nan_metric.fro = float("nan")
    nan_metric.relative_fro = float("nan")
    eigen_state = EigenState(
        values=values,
        vectors=Matrix(vectors),
        positive_count=classes["positive_count"],
        negative_count=classes["negative_count"],
        zero_count=classes["zero_count"],
        condition_number=classes["condition_number"],
        min_eigenvalue=float(values[0]) if values.size else float("nan"),
        max_eigenvalue=float(values[-1]) if values.size else float("nan"),
        min_positive_eigenvalue=classes["min_positive"],
        max_abs_eigenvalue=classes["scale"],
        sweeps=0,
    )
    return TransformResult(
        transform=Matrix(nan),
        reconstruction_error=nan_metric,
        gradient=Matrix(nan),
        eigenvalues=values,
        eigenvectors=Matrix(vectors),
        eigen_state=eigen_state,
        residual=nan_metric,
        reconstruction=Matrix(nan),
        domain_state=classes["state"],
        status=classes["state"].value,
        ok=False,
        condition_number=classes["condition_number"],
        input_asymmetry=input_asymmetry,
        input_asymmetry_fro_relative=input_asymmetry_relative,
        gradient_symmetry_max_abs=float("nan"),
        output_symmetry_max_abs=float("nan"),
        scratch_bytes=int(a.size * np.dtype(np.float64).itemsize),
        input_bytes=int(a.size * np.dtype(np.float64).itemsize),
        workspace_ratio=1.0,
        native_seconds=0.0,
        wall_seconds=wall_seconds,
        jacobi_sweeps=0,
        method=method,
        generation=generation,
        upstream=upstream_matrix,
        matrix_identity=matrix_id,
        metadata={"policy": policy.value},
    )


def _high_precision_result(
    a: np.ndarray,
    upstream: Any,
    *,
    policy: Policy,
    floor: float | None,
    input_asymmetry: float,
    input_asymmetry_relative: float,
    generation: Any,
    matrix_id: str,
    started: float,
    dps: int,
    compute_gradient: bool,
) -> TransformResult:
    from .reference import high_precision_solve

    solved = high_precision_solve(
        a,
        upstream=upstream,
        policy=policy.value,
        floor=floor,
        dps=dps,
    )
    values = solved["eigenvalues"]
    vectors = solved["eigenvectors"]
    state = DomainState(solved["state"])
    if not solved["usable"]:
        classes = {
            "state": state,
            "positive_count": solved["positive_count"],
            "negative_count": solved["negative_count"],
            "zero_count": solved["zero_count"],
            "condition_number": solved["condition_number"],
            "min_positive": solved["min_positive"],
            "scale": solved["scale"],
        }
        return _invalid_transform_result(
            a,
            values,
            vectors,
            classes,
            upstream_matrix=None if upstream is None else Matrix(upstream),
            input_asymmetry=input_asymmetry,
            input_asymmetry_relative=input_asymmetry_relative,
            policy=policy,
            generation=generation,
            matrix_id=matrix_id,
            wall_seconds=time.perf_counter() - started,
            method=f"mpmath-{dps}",
        )
    gradient = solved["gradient"] if compute_gradient else np.zeros_like(a)
    residual_array = solved["residual"]
    metric = metrics_for_residual(residual_array, float(np.linalg.norm(a)))
    reconstruction = solved["reconstruction"]
    output_symmetry = float(np.max(np.abs(solved["transform"] - solved["transform"].T)))
    gradient_symmetry = float(np.max(np.abs(gradient - gradient.T))) if a.size else 0.0
    eigen_state = EigenState(
        values=values,
        vectors=Matrix(vectors),
        positive_count=solved["positive_count"],
        negative_count=solved["negative_count"],
        zero_count=solved["zero_count"],
        condition_number=solved["condition_number"],
        min_eigenvalue=float(values[0]) if values.size else float("nan"),
        max_eigenvalue=float(values[-1]) if values.size else float("nan"),
        min_positive_eigenvalue=solved["min_positive"],
        max_abs_eigenvalue=solved["scale"],
        off_diagonal_norm=float(np.linalg.norm(a - np.diag(np.diag(a)))),
        sweeps=0,
    )
    scratch = int(a.size * np.dtype(np.float64).itemsize)
    return TransformResult(
        transform=Matrix(solved["transform"]),
        reconstruction_error=metric,
        gradient=Matrix(gradient),
        eigenvalues=values,
        eigenvectors=Matrix(vectors),
        eigen_state=eigen_state,
        residual=metric,
        reconstruction=Matrix(reconstruction),
        domain_state=state,
        status="ok" if state is DomainState.SPD else state.value,
        ok=True,
        condition_number=solved["condition_number"],
        input_asymmetry=input_asymmetry,
        input_asymmetry_fro_relative=input_asymmetry_relative,
        gradient_symmetry_max_abs=gradient_symmetry,
        output_symmetry_max_abs=output_symmetry,
        scratch_bytes=scratch,
        input_bytes=scratch,
        workspace_ratio=1.0,
        native_seconds=time.perf_counter() - started,
        wall_seconds=time.perf_counter() - started,
        jacobi_sweeps=0,
        method=f"mpmath-{dps}",
        generation=generation,
        upstream=None if upstream is None else Matrix(upstream),
        matrix_identity=matrix_id,
        metadata={"policy": policy.value, "precision_dps": dps},
    )


def _native_result(
    a: np.ndarray,
    upstream: Any,
    *,
    policy: Policy,
    input_asymmetry: float,
    input_asymmetry_relative: float,
    generation: Any,
    matrix_id: str,
    started: float,
    compute_gradient: bool,
) -> TransformResult:
    from .native import native_transform

    native = native_transform(
        a,
        upstream,
        policy=policy,
        symmetrize=False,
        compute_gradient=compute_gradient,
    )
    stats = native["stats"]
    values = np.asarray(native["eigenvalues"], dtype=np.float64)
    vectors = np.asarray(native["eigenvectors"], dtype=np.float64)
    off_norm = float(np.linalg.norm(a - np.diag(np.diag(a))))
    classes = {
        "state": (
            DomainState.SPD
            if stats.negative_count == 0 and stats.zero_count == 0
            else DomainState.INDEFINITE
            if stats.negative_count and stats.positive_count
            else DomainState.NON_POSITIVE_DEFINITE
            if stats.negative_count
            else DomainState.SINGULAR
        ),
        "positive_count": stats.positive_count,
        "negative_count": stats.negative_count,
        "zero_count": stats.zero_count,
        "condition_number": stats.condition_number,
        "min_positive": stats.min_positive_eigenvalue,
        "scale": stats.max_abs_eigenvalue,
    }
    if native["code"] == 2:
        result = _invalid_transform_result(
            a,
            values,
            vectors,
            classes,
            upstream_matrix=None if upstream is None else Matrix(upstream),
            input_asymmetry=input_asymmetry,
            input_asymmetry_relative=input_asymmetry_relative,
            policy=policy,
            generation=generation,
            matrix_id=matrix_id,
            wall_seconds=time.perf_counter() - started,
            method="native",
        )
        result.scratch_bytes = int(stats.native_scratch_bytes)
        result.workspace_ratio = (
            result.scratch_bytes / float(a.size * np.dtype(np.float64).itemsize)
            if a.size
            else 1.0
        )
        result.native_seconds = float(stats.elapsed_seconds)
        result.jacobi_sweeps = int(stats.jacobi_sweeps)
        if policy is Policy.RAISE:
            raise NonPositiveDefiniteError(
                f"matrix is not positive definite: {classes['state'].value}",
                eigenvalues=values,
                state=classes["state"].value,
            )
        return result
    if native["code"] != 0:
        raise MisqrtError(f"native transform failed with code {native['code']}")
    y = np.asarray(native["transform"], dtype=np.float64)
    gradient = np.asarray(native["gradient"], dtype=np.float64)
    residual = np.asarray(native["residual"], dtype=np.float64)
    metric = ErrorMetric(
        stats.residual_max_abs,
        data=residual,
        max_abs=stats.residual_max_abs,
        fro=stats.residual_fro,
        relative_fro=stats.residual_relative_fro,
    )
    reconstruction = residual.copy()
    eigen_state = EigenState(
        values=values,
        vectors=Matrix(vectors),
        positive_count=stats.positive_count,
        negative_count=stats.negative_count,
        zero_count=stats.zero_count,
        condition_number=stats.condition_number,
        min_eigenvalue=float(values[0]) if values.size else float("nan"),
        max_eigenvalue=float(values[-1]) if values.size else float("nan"),
        min_positive_eigenvalue=stats.min_positive_eigenvalue,
        max_abs_eigenvalue=stats.max_abs_eigenvalue,
        off_diagonal_norm=off_norm,
        sweeps=stats.jacobi_sweeps,
    )
    scratch = int(stats.native_scratch_bytes)
    input_bytes = int(a.size * np.dtype(np.float64).itemsize)
    return TransformResult(
        transform=Matrix(y),
        reconstruction_error=metric,
        gradient=Matrix(gradient),
        eigenvalues=values,
        eigenvectors=Matrix(vectors),
        eigen_state=eigen_state,
        residual=metric,
        reconstruction=Matrix(reconstruction),
        domain_state=classes["state"],
        status="ok" if classes["state"] is DomainState.SPD else classes["state"].value,
        ok=True,
        condition_number=stats.condition_number,
        input_asymmetry=input_asymmetry,
        input_asymmetry_fro_relative=input_asymmetry_relative,
        gradient_symmetry_max_abs=float(np.max(np.abs(gradient - gradient.T))) if a.size else 0.0,
        output_symmetry_max_abs=float(stats.output_symmetry_max_abs),
        scratch_bytes=scratch,
        input_bytes=input_bytes,
        workspace_ratio=scratch / input_bytes if input_bytes else 1.0,
        native_seconds=float(stats.elapsed_seconds),
        wall_seconds=time.perf_counter() - started,
        jacobi_sweeps=int(stats.jacobi_sweeps),
        method="native",
        generation=generation,
        upstream=None if upstream is None else Matrix(upstream),
        matrix_identity=matrix_id,
        metadata={
            "policy": policy.value,
            "native_residual_max_abs": stats.residual_max_abs,
            "native_off_norm": stats.jacobi_off_norm,
        },
    )


def transform_matrix(
    matrix: Any,
    upstream: Any = None,
    *,
    policy: Any = Policy.STRICT,
    symmetrize_input: bool = True,
    floor: float | None = None,
    compute_gradient: bool = True,
    high_precision: Any = "auto",
    precision_threshold: float = 1.0e8,
    dps: int = 100,
    native: Any = False,
    generation: Any = None,
    method: str = "python",
    **kwargs: Any,
) -> TransformResult:
    """Compute ``A ** -0.5`` and its symmetric input gradient."""

    upstream = _resolve_upstream(upstream, kwargs)
    if "symmetrize" in kwargs:
        symmetrize_input = bool(kwargs.pop("symmetrize"))
    if "symmetric" in kwargs:
        symmetrize_input = bool(kwargs.pop("symmetric"))
    if "force_symmetric" in kwargs:
        symmetrize_input = bool(kwargs.pop("force_symmetric"))
    if "regularization_floor" in kwargs:
        floor = float(kwargs.pop("regularization_floor"))
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"unexpected keyword argument(s): {unknown}")
    resolved_policy = normalize_policy(policy)
    started = time.perf_counter()
    raw = as_square_matrix(matrix)
    if symmetrize_input:
        a, asymmetry, asymmetry_relative = symmetrize(raw)
    else:
        a = raw
        asymmetry = 0.0
        asymmetry_relative = 0.0
    matrix_id = matrix_identity(a, generation=generation)
    if a.shape == (0, 0):
        empty_matrix = Matrix(np.zeros((0, 0), dtype=np.float64))
        empty_metric = ErrorMetric(0.0, data=np.zeros((0, 0)), max_abs=0.0, fro=0.0, relative_fro=0.0)
        eigen_state = EigenState(
            values=np.zeros(0, dtype=np.float64),
            vectors=empty_matrix,
            condition_number=0.0,
            min_eigenvalue=0.0,
            max_eigenvalue=0.0,
            min_positive_eigenvalue=0.0,
            max_abs_eigenvalue=0.0,
        )
        return TransformResult(
            transform=empty_matrix,
            reconstruction_error=empty_metric,
            gradient=empty_matrix,
            eigenvalues=np.zeros(0, dtype=np.float64),
            eigenvectors=empty_matrix,
            eigen_state=eigen_state,
            residual=empty_metric,
            reconstruction=empty_matrix,
            condition_number=0.0,
            input_asymmetry=asymmetry,
            input_asymmetry_fro_relative=asymmetry_relative,
            workspace_ratio=1.0,
            method=str(native).lower() if native else "python",
            generation=generation,
            upstream=None if upstream is None else Matrix(upstream),
            matrix_identity=matrix_id,
        )
    native_requested = (
        native is True
        or str(native).lower() in ("always", "native", "cpp", "c++")
        or str(method).lower() in ("native", "cpp", "c++")
    )
    if str(native).lower() == "auto":
        try:
            from .native import native_available

            native_requested = native_available()
        except (MisqrtError, OSError):
            native_requested = False
    if native_requested:
        native_result = _native_result(
            a,
            upstream,
            policy=resolved_policy,
            input_asymmetry=asymmetry,
            input_asymmetry_relative=asymmetry_relative,
            generation=generation,
            matrix_id=matrix_id,
            started=started,
            compute_gradient=compute_gradient,
        )
        native_residual = float(native_result.metadata.get("native_residual_max_abs", 0.0))
        if (
            high_precision != False
            and (
                native_residual > 5.0e-9
                or native_result.condition_number >= float(precision_threshold)
            )
        ):
            return _high_precision_result(
                a,
                upstream,
                policy=resolved_policy,
                floor=floor,
                input_asymmetry=asymmetry,
                input_asymmetry_relative=asymmetry_relative,
                generation=generation,
                matrix_id=matrix_id,
                started=started,
                dps=int(dps),
                compute_gradient=compute_gradient,
            )
        return native_result
    values, vectors, off_norm = decompose_symmetric(a)
    classes = classify_eigenvalues(values)
    upstream_matrix = None if upstream is None else Matrix(upstream)
    weights, usable = inverse_sqrt_weights(values, classes, resolved_policy, floor=floor)
    wall_seconds = time.perf_counter() - started

    if not usable:
        if resolved_policy is Policy.RAISE:
            raise NonPositiveDefiniteError(
                f"matrix is not positive definite: {classes['state'].value}",
                eigenvalues=values,
                state=classes["state"].value,
            )
        return _invalid_transform_result(
            a,
            values,
            vectors,
            classes,
            upstream_matrix=upstream_matrix,
            input_asymmetry=asymmetry,
            input_asymmetry_relative=asymmetry_relative,
            policy=resolved_policy,
            generation=generation,
            matrix_id=matrix_id,
            wall_seconds=wall_seconds,
            method=method,
        )

    y = build_transform(vectors, weights)
    residual, residual_metric = reconstruction_residual(a, y)
    condition = float(classes["condition_number"])
    should_refine = bool(high_precision is True) or (
        high_precision != False
        and (
            not np.isfinite(condition)
            or condition >= float(precision_threshold)
            or float(residual_metric) > 5.0e-9
        )
    )
    if should_refine:
        return _high_precision_result(
            a,
            upstream,
            policy=resolved_policy,
            floor=floor,
            input_asymmetry=asymmetry,
            input_asymmetry_relative=asymmetry_relative,
            generation=generation,
            matrix_id=matrix_id,
            started=started,
            dps=int(dps),
            compute_gradient=compute_gradient,
        )
    reconstruction, reconstruction_metric = reconstruction_from_inverse(a, y)
    if compute_gradient:
        if upstream is None:
            gradient_data = backward_from_decomposition(
                values,
                vectors,
                y,
                positive_mask=values > 0.0,
                default_to_transform=y,
            )
        else:
            gradient_data = backward_from_decomposition(
                values,
                vectors,
                upstream_matrix.data,
                positive_mask=values > 0.0,
            )
        gradient_data = 0.5 * (gradient_data + gradient_data.T)
    else:
        gradient_data = np.zeros_like(a)
    gradient_symmetry = float(np.max(np.abs(gradient_data - gradient_data.T))) if a.size else 0.0
    output_symmetry = float(np.max(np.abs(y - y.T))) if a.size else 0.0
    eigen_state = EigenState(
        values=values,
        vectors=Matrix(vectors),
        positive_count=classes["positive_count"],
        negative_count=classes["negative_count"],
        zero_count=classes["zero_count"],
        condition_number=classes["condition_number"],
        min_eigenvalue=float(values[0]),
        max_eigenvalue=float(values[-1]),
        min_positive_eigenvalue=classes["min_positive"],
        max_abs_eigenvalue=classes["scale"],
        off_diagonal_norm=off_norm,
        sweeps=0,
    )
    scratch = int(a.size * np.dtype(np.float64).itemsize)
    return TransformResult(
        transform=Matrix(y),
        reconstruction_error=residual_metric,
        gradient=Matrix(gradient_data),
        eigenvalues=values,
        eigenvectors=Matrix(vectors),
        eigen_state=eigen_state,
        residual=residual_metric,
        reconstruction=Matrix(reconstruction),
        domain_state=classes["state"],
        status="ok",
        ok=True,
        condition_number=classes["condition_number"],
        input_asymmetry=asymmetry,
        input_asymmetry_fro_relative=asymmetry_relative,
        gradient_symmetry_max_abs=gradient_symmetry,
        output_symmetry_max_abs=output_symmetry,
        scratch_bytes=scratch,
        input_bytes=scratch,
        workspace_ratio=1.0,
        native_seconds=wall_seconds,
        wall_seconds=wall_seconds,
        jacobi_sweeps=0,
        method=method,
        generation=generation,
        upstream=upstream_matrix,
        matrix_identity=matrix_id,
        metadata={
            "policy": resolved_policy.value,
            "reconstruction_error_metric": reconstruction_metric.max_abs,
            "off_diagonal_norm": off_norm,
            "negative_tolerance": classes["negative_tolerance"],
        },
    )


class MatrixInverseSqrt:
    """Reusable transform engine with policy defaults and explicit backward."""

    def __init__(
        self,
        policy: Any = Policy.STRICT,
        *,
        symmetrize: bool = True,
        native: Any = "auto",
        compute_gradient: bool = True,
        floor: float | None = None,
        high_precision: Any = "auto",
        precision_threshold: float = 1.0e8,
        dps: int = 100,
        **kwargs: Any,
    ):
        if kwargs:
            if "symmetrize_input" in kwargs:
                symmetrize = bool(kwargs.pop("symmetrize_input"))
            if "regularization_floor" in kwargs:
                floor = float(kwargs.pop("regularization_floor"))
            if kwargs:
                unknown = ", ".join(sorted(kwargs))
                raise TypeError(f"unexpected keyword argument(s): {unknown}")
        self.policy = normalize_policy(policy)
        self.symmetrize = bool(symmetrize)
        self.native = native
        self.compute_gradient = bool(compute_gradient)
        self.floor = floor
        self.high_precision = high_precision
        self.precision_threshold = float(precision_threshold)
        self.dps = int(dps)
        self.generation: Any = None
        self.last_result: TransformResult | None = None
        self._assembler: Any = None

    def transform(self, matrix: Any, upstream: Any = None, **kwargs: Any) -> TransformResult:
        upstream = _resolve_upstream(upstream, kwargs)
        generation = kwargs.pop("generation", self.generation)
        method = kwargs.pop("method", "python")
        native = kwargs.pop("native", self.native)
        high_precision = kwargs.pop("high_precision", self.high_precision)
        result = transform_matrix(
            matrix,
            upstream,
            policy=kwargs.pop("policy", self.policy),
            symmetrize_input=kwargs.pop("symmetrize", self.symmetrize),
            floor=kwargs.pop("floor", self.floor),
            compute_gradient=kwargs.pop("compute_gradient", self.compute_gradient),
            high_precision=high_precision,
            precision_threshold=kwargs.pop("precision_threshold", self.precision_threshold),
            dps=kwargs.pop("dps", self.dps),
            native=native,
            generation=generation,
            method=method,
            **kwargs,
        )
        self.generation = generation
        self.last_result = result
        return result

    forward = transform
    __call__ = transform

    def inverse_sqrt(self, matrix: Any, upstream: Any = None, **kwargs: Any) -> TransformResult:
        return self.transform(matrix, upstream, **kwargs)

    def backward(self, matrix_or_result: Any, upstream: Any = None, **kwargs: Any) -> Matrix:
        if isinstance(matrix_or_result, TransformResult):
            return matrix_or_result.backward(upstream)
        result = self.transform(matrix_or_result, upstream, **kwargs)
        return result.gradient

    def reset(self, generation: Any = None) -> None:
        self.generation = generation
        self.last_result = None
        self._assembler = None

    def begin(self, size: int | None = None, *, generation: Any = None, **kwargs: Any):
        from .chunking import BlockAssembler

        if generation is not None:
            self.generation = generation
        self._assembler = BlockAssembler(
            size=size,
            engine=self,
            generation=self.generation,
            **kwargs,
        )
        return self._assembler

    def blocks(self, size: int | None = None, *, generation: Any = None, **kwargs: Any):
        return self.begin(size, generation=generation, **kwargs)

    def add_block(self, block: Any = None, *args: Any, **kwargs: Any):
        if self._assembler is None:
            size = kwargs.pop("size", None)
            self.begin(size)
        return self._assembler.add_block(block, *args, **kwargs)

    add = add_block
    push = add_block
    feed = add_block
    deliver = add_block
    submit = add_block

    def finalize(self, *args: Any, **kwargs: Any) -> TransformResult:
        if self._assembler is None:
            raise MisqrtError("no block stream is active; call begin(size) first")
        result = self._assembler.finalize(*args, **kwargs)
        self.last_result = result
        self.generation = self._assembler.generation
        return result

    def transform_blocks(self, blocks: Any, size: int | None = None, upstream: Any = None, **kwargs: Any):
        assembler = self.begin(size, generation=kwargs.pop("generation", self.generation))
        for block in blocks:
            assembler.add_block(block)
        return assembler.finalize(upstream=upstream, **kwargs)

    transform_shards = transform_blocks
    finalize_blocks = finalize


MatrixInverseSqrtTransform = MatrixInverseSqrt
InverseSquareRootTransform = MatrixInverseSqrt
InverseSqrtTransform = MatrixInverseSqrt
MisqrtEngine = MatrixInverseSqrt
MatrixInverseSqrtEngine = MatrixInverseSqrt
TransformEngine = MatrixInverseSqrt
MatrixInverseSquareRootEngine = MatrixInverseSqrt
MisqrtTransform = MatrixInverseSqrt
MatrixInvSqrt = MatrixInverseSqrt
InvSqrtEngine = MatrixInverseSqrt
StreamingEngine = MatrixInverseSqrt
ChunkedEngine = MatrixInverseSqrt
IncrementalTransform = MatrixInverseSqrt


def matrix_inverse_sqrt(
    matrix: Any,
    upstream: Any = None,
    *,
    policy: Any = Policy.STRICT,
    symmetrize_input: bool = True,
    compute_gradient: bool = True,
    **kwargs: Any,
) -> TransformResult:
    return transform_matrix(
        matrix,
        upstream,
        policy=policy,
        symmetrize_input=symmetrize_input,
        compute_gradient=compute_gradient,
        **kwargs,
    )


inverse_sqrt = matrix_inverse_sqrt
matrix_inv_sqrt = matrix_inverse_sqrt
inv_sqrt = matrix_inverse_sqrt
misqrt = matrix_inverse_sqrt
transform = matrix_inverse_sqrt
forward = matrix_inverse_sqrt


def backward(matrix: Any, upstream: Any = None, **kwargs: Any) -> Matrix:
    return matrix_inverse_sqrt(matrix, upstream, **kwargs).gradient


backward_gradient = backward
input_gradient = backward


def __getattr__(name: str):
    lower = name.lower()
    if "result" in lower or "output" in lower:
        return TransformResult
    if "plan" in lower:
        from .planner import TransformPlan

        return TransformPlan
    if "engine" in lower or "transform" in lower:
        return MatrixInverseSqrt
    raise AttributeError(name)

