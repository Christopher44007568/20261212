"""Correctness, edge-case, memory and throughput tests for batch_quantize."""

import math

import numpy as np
import pytest

from batch_quantize import (
    BatchQuantizer,
    QuantizeResult,
    quantize_batch,
    quantize_reference,
)

NDIGITS_FAST = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 18, 22]
NDIGITS_EXACT_ONLY = [-3, -1, 23, 30]


def assert_same_result(a: QuantizeResult, b: QuantizeResult):
    assert a.errors == b.errors
    assert a.coverage == b.coverage
    assert a.remainder_state == b.remainder_state
    np.testing.assert_array_equal(a.integers, b.integers)
    np.testing.assert_array_equal(a.directions, b.directions)
    np.testing.assert_array_equal(a.remainders, b.remainders)  # NaN == NaN here


def check_vs_reference(values, ndigits):
    batch = quantize_batch(values, ndigits)
    ref = quantize_reference(values, ndigits)
    assert_same_result(batch, ref)
    return batch


# ---------------------------------------------------------------- negative zero

def test_negative_zero_is_exact_zero():
    for nd in NDIGITS_FAST:
        r = check_vs_reference([-0.0], nd)
        assert r.integers[0] == 0
        assert r.directions[0] == 0
        assert r.remainders[0] == 0.0
        assert not np.signbit(r.remainders[0]), "negative zero remainder leaked"
        assert r.errors == []


def test_tiny_negative_rounds_up_to_zero():
    r = check_vs_reference([-0.4, -0.1, -1e-9], 0)
    np.testing.assert_array_equal(r.integers, [0, 0, 0])
    np.testing.assert_array_equal(r.directions, [1, 1, 1])  # rounded up
    assert r.remainder_state == pytest.approx(-0.5 - 1e-9)


# ---------------------------------------------------------------- rounding ties

TIE_VALUES = [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5]


def test_half_even_ties():
    r = check_vs_reference(TIE_VALUES, 0)
    np.testing.assert_array_equal(
        r.integers, [0, 2, 2, 4, 0, -2, -2, -4]
    )


def test_decimal_boundaries():
    values = [0.05, 0.15, 0.25, 2.675, 1.005, 0.125, 0.375, 16.235, 0.045]
    for nd in [0, 1, 2, 3, 4, 6, 8]:
        check_vs_reference(values, nd)


def test_near_tie_nextafter():
    base = [0.5, 1.5, 2.5, -0.5, 100.5, 1e6 + 0.5]
    values = []
    for v in base:
        values.append(v)
        values.append(np.nextafter(v, np.inf))
        values.append(np.nextafter(v, -np.inf))
    for nd in [0, 1, 2, 5]:
        check_vs_reference(values, nd)


# ---------------------------------------------------------------- extremes

EXTREME_VALUES = [
    0.0, -0.0,
    1e300, -1e300, 1e-300, -1e-300,
    5e-324, -5e-324,                # smallest subnormals
    2.2250738585072014e-308,        # smallest normal
    1.7976931348623157e308, -1.7976931348623157e308,
    9.223372036854776e18, -9.223372036854776e18,   # around 2**63
    9.2e18, -9.2e18, 1e18, -1e18,
    4.5e15, -4.5e15,                # around 2**52
    float("inf"), float("-inf"), float("nan"),
]


@pytest.mark.parametrize("nd", NDIGITS_FAST + NDIGITS_EXACT_ONLY)
def test_extremes(nd):
    r = check_vs_reference(EXTREME_VALUES, nd)
    # non-finite inputs must always be reported as error positions
    for i in range(len(EXTREME_VALUES) - 3, len(EXTREME_VALUES)):
        assert i in r.errors
    # every error position carries the neutral error triple
    for i in r.errors:
        assert r.integers[i] == 0
        assert r.directions[i] == 0
        assert math.isnan(r.remainders[i])


def test_overflow_positions_are_errors():
    r = check_vs_reference([1e300, 1.0, -1e300], 18)
    assert r.errors == [0, 2]
    assert r.integers[0] == 0 and r.integers[2] == 0
    assert math.isnan(r.remainders[0]) and math.isnan(r.remainders[2])
    assert r.coverage == (10 ** 18, 10 ** 18)


# ---------------------------------------------------------------- empty batches

def test_empty_batch():
    r = quantize_batch([], 4)
    assert r.integers.size == 0
    assert r.directions.size == 0
    assert r.remainders.size == 0
    assert r.remainder_state == 0.0
    assert r.coverage is None
    assert r.errors == []
    assert_same_result(r, quantize_reference([], 4))


def test_empty_batch_does_not_inherit_remainder():
    q = BatchQuantizer(2)
    first = q.quantize([0.123, 4.567])
    assert first.remainder_state != 0.0
    empty = q.quantize([])
    assert empty.remainder_state == 0.0
    assert empty.coverage is None
    assert empty.errors == []
    # a following batch must be unaffected by both previous calls
    again = q.quantize([0.123, 4.567])
    assert_same_result(again, first)


# ---------------------------------------------------------------- tail items

TAIL_VALUES = [2.675, -0.5, 0.05, 1e-300, -0.0, 9.2e18, 0.5, -2.5]
BATCH_SIZES = [1, 2, 3, 4095, 4096, 4097, 8191, 8192, 8193]


@pytest.mark.parametrize("tail", TAIL_VALUES)
def test_tail_direction_independent_of_batch_size(tail):
    rng = np.random.default_rng(7)
    expected = quantize_reference([tail], 3)
    for size in BATCH_SIZES:
        data = np.concatenate([rng.standard_normal(size - 1) * 100, [tail]])
        r = quantize_batch(data, 3)
        assert r.integers[-1] == expected.integers[0]
        assert r.directions[-1] == expected.directions[0]
        np.testing.assert_array_equal(
            r.remainders[-1:], expected.remainders
        )


# ---------------------------------------------------------------- cross-batch

def test_cross_batch_calls_match_fresh_reference():
    rng = np.random.default_rng(11)
    q = BatchQuantizer(3)
    batch_a = rng.standard_normal(5000) * 1000
    batch_b = rng.standard_normal(3000) * 0.01

    r_a1 = q.quantize(batch_a)
    r_b1 = q.quantize(batch_b)
    q.quantize([])                      # empty batch in between
    r_a2 = q.quantize(batch_a)
    r_b2 = q.quantize(batch_b)

    assert_same_result(r_a1, r_a2)
    assert_same_result(r_b1, r_b2)
    assert_same_result(r_a1, quantize_reference(batch_a, 3))
    assert_same_result(r_b1, quantize_reference(batch_b, 3))


# ---------------------------------------------------------------- error positions

def test_error_positions_and_coverage():
    values = [1.5, float("nan"), 2.5, float("inf"), -3.5, 1e300]
    r = check_vs_reference(values, 0)
    assert r.errors == [1, 3, 5]
    np.testing.assert_array_equal(r.integers, [2, 0, 2, 0, -4, 0])
    np.testing.assert_array_equal(r.directions, [1, 0, -1, 0, -1, 0])
    assert math.isnan(r.remainders[1])
    assert math.isnan(r.remainders[3])
    assert math.isnan(r.remainders[5])
    assert r.coverage == (-4, 2)
    assert r.remainder_state == pytest.approx(-0.5 + 0.5 + 0.5)


# ---------------------------------------------------------------- fuzz vs reference

def _fuzz_values(rng, n):
    parts = [
        rng.standard_normal(n) * 1e-6,
        rng.standard_normal(n),
        rng.standard_normal(n) * 1e6,
        rng.integers(-10**6, 10**6, n).astype(np.float64) / 100.0,
        rng.integers(-1000, 1000, n).astype(np.float64) + 0.5,   # exact ties
        rng.standard_normal(n) * 1e15,
    ]
    return np.concatenate(parts)


@pytest.mark.parametrize("nd", NDIGITS_FAST + NDIGITS_EXACT_ONLY)
def test_fuzz_matches_reference(nd):
    rng = np.random.default_rng(1234 + nd)
    values = _fuzz_values(rng, 400)
    check_vs_reference(values, nd)


@pytest.mark.parametrize("size", [0, 1, 7, 100, 4096, 4097, 20011])
def test_various_sizes(size):
    rng = np.random.default_rng(size)
    values = rng.standard_normal(size) * 1234.5
    check_vs_reference(values, 4)


@pytest.mark.parametrize("nd", [0, 2, 7, 13, 22])
def test_random_bit_patterns(nd):
    # arbitrary float64 bit patterns: subnormals, huge/tiny magnitudes, ...
    rng = np.random.default_rng(nd * 977)
    bits = rng.integers(0, 2**64, 3000, dtype=np.uint64)
    values = bits.view(np.float64)
    values = values[np.isfinite(values)]  # non-finite covered elsewhere
    check_vs_reference(values, nd)


# ---------------------------------------------------------------- remainder state

def test_remainder_state_is_exact_fsum():
    rng = np.random.default_rng(5)
    values = rng.standard_normal(10000) * 50
    r = quantize_batch(values, 2)
    assert r.remainder_state == math.fsum(r.remainders.tolist())
    assert r.remainder_state == quantize_reference(values, 2).remainder_state


# ---------------------------------------------------------------- throughput

def test_throughput_at_least_8x():
    import time

    rng = np.random.default_rng(99)
    values = rng.standard_normal(100_000) * 1000

    t0 = time.perf_counter()
    ref = quantize_reference(values, 4)
    t1 = time.perf_counter()
    batch = quantize_batch(values, 4)
    t2 = time.perf_counter()

    assert_same_result(batch, ref)
    speedup = (t1 - t0) / max(t2 - t1, 1e-9)
    assert speedup >= 8.0, f"speedup only {speedup:.1f}x"


# ---------------------------------------------------------------- memory

def _peak_rss_bytes():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024
    return None


def test_extra_memory_below_10_percent_of_outputs():
    peak = _peak_rss_bytes()
    if peak is None:
        pytest.skip("VmHWM unavailable")

    rng = np.random.default_rng(21)
    values = rng.standard_normal(1_000_000) * 1000

    quantize_batch(values, 4)  # warm up allocator caches
    before = _peak_rss_bytes()
    result = quantize_batch(values, 4)
    after = _peak_rss_bytes()

    out_bytes = (
        result.integers.nbytes + result.directions.nbytes + result.remainders.nbytes
    )
    extra = max(0, after - before - out_bytes)
    assert extra < 0.10 * out_bytes, (
        f"extra memory {extra} bytes >= 10% of outputs {out_bytes} bytes"
    )
