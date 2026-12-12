from __future__ import annotations

import numpy as np

from minv_sqrt import DomainState, NonPositiveDefiniteError, matrix_inverse_sqrt
from minv_sqrt.reference import high_precision_inverse_sqrt, high_precision_solve, scaled_max_error


def spd_matrix(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    return factor @ factor.T + np.eye(n)


def test_spd_matches_decimal_output_and_gradient() -> None:
    a = spd_matrix(5, 11)
    result = matrix_inverse_sqrt(a, high_precision=False)
    reference = high_precision_inverse_sqrt(a, dps=100)
    assert scaled_max_error(result.transform.data, reference["transform"]) < 1e-12
    assert scaled_max_error(result.gradient.data, reference["gradient"]) < 1e-12
    assert result.output_symmetry_max_abs == 0.0
    assert result.reconstruction_error < 1e-12


def test_upstream_gradient_matches_decimal() -> None:
    a = spd_matrix(4, 17)
    rng = np.random.default_rng(18)
    upstream = rng.normal(size=a.shape)
    result = matrix_inverse_sqrt(a, upstream=upstream)
    reference = high_precision_solve(a, upstream=upstream, dps=100)
    assert scaled_max_error(result.gradient.data, reference["gradient"]) < 1e-10


def test_asymmetric_delivery_is_canonicalized() -> None:
    symmetric = spd_matrix(4, 23)
    asymmetric = symmetric.copy()
    asymmetric[0, 1] += 2e-4
    asymmetric[1, 0] -= 2e-4
    canonical = 0.5 * (asymmetric + asymmetric.T)
    delivered = matrix_inverse_sqrt(asymmetric)
    expected = matrix_inverse_sqrt(canonical)
    assert delivered.input_asymmetry > 0
    assert np.max(np.abs(delivered.transform.data - expected.transform.data)) < 1e-12
    assert delivered.output_symmetry_max_abs == 0.0


def test_extreme_dynamic_range_uses_relative_parity() -> None:
    rng = np.random.default_rng(31)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    values = np.geomspace(1e-6, 1e6, 4)
    matrix = q @ np.diag(values) @ q.T
    matrix = 0.5 * (matrix + matrix.T)
    result = matrix_inverse_sqrt(matrix)
    reference = high_precision_inverse_sqrt(matrix, dps=100)
    assert scaled_max_error(result.transform.data, reference["transform"]) < 1e-6
    assert result.output_symmetry_max_abs == 0.0


def test_extreme_scale_strict_absolute_parity() -> None:
    base = spd_matrix(3, 37)
    for scale in (1e-100, 1e100):
        matrix = base * scale
        result = matrix_inverse_sqrt(matrix)
        reference = high_precision_inverse_sqrt(matrix, dps=100)
        assert scaled_max_error(result.transform.data, reference["transform"]) < 1e-6
        assert scaled_max_error(result.gradient.data, reference["gradient"]) < 1e-6


def test_indefinite_and_singular_nonpositive_policies() -> None:
    indefinite = np.diag([2.0, -1.0])
    reported = matrix_inverse_sqrt(indefinite, policy="strict")
    assert reported.status == DomainState.INDEFINITE
    assert not reported.ok
    try:
        matrix_inverse_sqrt(indefinite, policy="raise")
    except NonPositiveDefiniteError:
        pass
    else:
        raise AssertionError("strict raise policy did not reject an indefinite matrix")
    regularized = matrix_inverse_sqrt(indefinite, policy="clamp")
    assert regularized.ok
    assert np.all(np.isfinite(regularized.transform.data))
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    pseudo = matrix_inverse_sqrt(singular, policy="pseudo")
    assert pseudo.status == DomainState.SINGULAR
    assert np.all(np.isfinite(pseudo.transform.data))


def test_near_singular_dense_direction_is_not_cut() -> None:
    rng = np.random.default_rng(41)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    matrix = q @ np.diag([1.0, 1e-4, 1e-8, 1e-12]) @ q.T
    matrix = 0.5 * (matrix + matrix.T)
    result = matrix_inverse_sqrt(matrix)
    reference = high_precision_inverse_sqrt(matrix, dps=120)
    assert scaled_max_error(result.transform.data, reference["transform"]) < 1e-6
    assert scaled_max_error(result.gradient.data, reference["gradient"]) < 1e-6
    assert result.eigen_state.min_positive_eigenvalue < 2e-12


def test_strict_policy_reports_domain_state() -> None:
    result = matrix_inverse_sqrt(np.array([[-1.0]]), policy="strict")
    assert result.state == DomainState.NON_POSITIVE_DEFINITE
    assert result.status == "non_positive_definite"
    assert not result.ok

