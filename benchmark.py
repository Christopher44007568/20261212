"""Throughput and temporary-space benchmark for batch polygon area."""

from __future__ import annotations

import sys
import time

import numpy as np

from batch_polygon_area import polygon_area_batch, polygon_area_reference


def peak_rss_bytes() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmHWM unavailable")


def same_result(actual, expected) -> bool:
    return (
        np.array_equal(actual.signed_areas, expected.signed_areas, equal_nan=True)
        and np.array_equal(actual.absolute_areas, expected.absolute_areas, equal_nan=True)
        and np.array_equal(actual.windings, expected.windings)
        and np.array_equal(actual.closed, expected.closed)
        and np.array_equal(actual.errors, expected.errors)
        and np.array_equal(actual.vertex_counts, expected.vertex_counts)
    )


def main() -> None:
    polygon_count = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    polygon_size = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    rng = np.random.default_rng(20261212)
    coords = rng.uniform(-1000.0, 1000.0, size=(polygon_count * polygon_size, 2))
    offsets = np.arange(
        0,
        (polygon_count + 1) * polygon_size,
        polygon_size,
        dtype=np.int64,
    )
    polygons = coords.reshape(polygon_count, polygon_size, 2).tolist()

    t0 = time.perf_counter()
    reference = polygon_area_reference(polygons)
    t1 = time.perf_counter()
    batch = polygon_area_batch(coords=coords, offsets=offsets)
    t2 = time.perf_counter()

    if not same_result(batch, reference):
        raise SystemExit("MISMATCH: batch result differs from the high-precision reference")

    reference_seconds = t1 - t0
    batch_seconds = t2 - t1
    speedup = reference_seconds / batch_seconds

    polygon_area_batch(coords=coords, offsets=offsets)
    before = peak_rss_bytes()
    measured = polygon_area_batch(coords=coords, offsets=offsets)
    after = peak_rss_bytes()
    output_bytes = sum(
        array.nbytes
        for array in measured.__dict__.values()
        if isinstance(array, np.ndarray)
    )
    extra_bytes = max(0, after - before - output_bytes)
    extra_ratio = extra_bytes / coords.nbytes

    print(f"polygons          = {polygon_count}")
    print(f"vertices/polygon  = {polygon_size}")
    print(f"reference         = {reference_seconds * 1e3:10.1f} ms")
    print(f"batch             = {batch_seconds * 1e3:10.1f} ms")
    print(f"speedup           = {speedup:10.1f}x   (requirement: >= 8x)")
    print(f"coordinates       = {coords.nbytes / 2**20:10.2f} MiB")
    print(
        f"extra memory      = {extra_bytes / 2**20:10.2f} MiB"
        f"  ({100.0 * extra_ratio:.2f}% of coordinates, requirement: < 5%)"
    )

    ok = speedup >= 8.0 and extra_ratio < 0.05
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
