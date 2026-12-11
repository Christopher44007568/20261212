"""Throughput and memory benchmark: batch path vs per-value reference path.

Run:  python3 benchmark.py [n] [ndigits]
"""

import sys
import time

import numpy as np

from batch_quantize import quantize_batch, quantize_reference


def _peak_rss_bytes():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmHWM unavailable")


def _same(a, b):
    return (
        a.errors == b.errors
        and a.coverage == b.coverage
        and a.remainder_state == b.remainder_state
        and np.array_equal(a.integers, b.integers)
        and np.array_equal(a.directions, b.directions)
        and np.array_equal(a.remainders, b.remainders, equal_nan=True)
    )


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    ndigits = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    rng = np.random.default_rng(20261212)
    unit = 10.0 ** -min(max(ndigits, 0), 22)  # keep quantized values in range
    values = np.concatenate([
        rng.standard_normal(n - 8) * 1000.0 * unit,
        np.array([0.5, -0.5, 2.675, 1.005, -0.0, 1e-300, 9.2e18, 0.05]),
    ])

    t0 = time.perf_counter()
    ref = quantize_reference(values, ndigits)
    t1 = time.perf_counter()
    batch = quantize_batch(values, ndigits)
    t2 = time.perf_counter()

    if not _same(batch, ref):
        raise SystemExit("MISMATCH: batch result differs from exact reference")

    ref_s = t1 - t0
    batch_s = t2 - t1
    speedup = ref_s / batch_s

    # memory: peak-RSS growth of a warm call beyond the output arrays
    quantize_batch(values, ndigits)  # warm up
    before = _peak_rss_bytes()
    result = quantize_batch(values, ndigits)
    after = _peak_rss_bytes()
    out_bytes = (
        result.integers.nbytes + result.directions.nbytes + result.remainders.nbytes
    )
    extra = max(0, after - before - out_bytes)

    print(f"n                 = {n}")
    print(f"ndigits           = {ndigits}")
    print(f"reference (1/value)= {ref_s * 1e3:10.1f} ms")
    print(f"batch              = {batch_s * 1e3:10.1f} ms")
    print(f"speedup            = {speedup:10.1f}x   (requirement: >= 8x)")
    print(f"output arrays      = {out_bytes / 2**20:10.2f} MiB")
    print(f"extra memory       = {extra / 2**20:10.2f} MiB"
          f"  ({100.0 * extra / out_bytes:.2f}% of outputs, requirement: < 10%)")
    print(f"errors             = {len(result.errors)}")
    print(f"coverage           = {result.coverage}")
    print(f"remainder_state    = {result.remainder_state!r}")

    ok = speedup >= 8.0 and extra < 0.10 * out_bytes
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
