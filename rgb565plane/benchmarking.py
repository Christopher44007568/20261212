"""Pairwise benchmark against the explicit naive per-pixel oracle."""

from __future__ import annotations

import platform
import resource
import subprocess
import time
from statistics import median

from .codec import ensure_native_library, pack_frame, restore_packed
from .model import Frame
from .reference import pack_frame_naive, restore_frame_naive

REQUIRED_SPEEDUP = 10.0


def make_pattern_frame(width: int, height: int, frame_id: str) -> Frame:
    pixel_count = width * height
    byte_count = pixel_count * 4
    pattern = bytes(range(256)) * ((byte_count + 255) // 256)
    return Frame(frame_id=frame_id, width=width, height=height, rgba=pattern[:byte_count])


def _naive_roundtrip(frames: list[Frame]) -> list[bytes]:
    restored: list[bytes] = []
    for index, frame in enumerate(frames):
        packed = pack_frame_naive(frame, index)
        restored.append(restore_frame_naive(packed))
    return restored


def _native_roundtrip(frames: list[Frame]) -> list[bytes]:
    restored: list[bytes] = []
    for index, frame in enumerate(frames):
        packed = pack_frame(frame, index, backend="native")
        restored.append(restore_packed(packed, backend="native"))
    return restored


def _time_once(function, frames: list[Frame]) -> float:
    started = time.perf_counter()
    function(frames)
    return time.perf_counter() - started


def _compiler_version() -> str:
    try:
        result = subprocess.run(
            ["cc", "--version"], check=True, capture_output=True, text=True, timeout=10
        )
        return result.stdout.splitlines()[0]
    except Exception:
        return "unknown"


def run_benchmark(
    *,
    pixels: int = 1_048_576,
    frame_count: int = 1,
    repeats: int = 7,
    warmup: int = 2,
) -> dict:
    ensure_native_library()

    width = 1024
    height = max(1, pixels // width)
    actual_pixels = width * height
    frames = [
        make_pattern_frame(width, height, f"bench-frame-{index:04d}")
        for index in range(frame_count)
    ]
    total_pixels = actual_pixels * frame_count

    naive_packed = pack_frame_naive(frames[0], 0)
    fast_packed = pack_frame(frames[0], 0, backend="native")
    correctness = (
        fast_packed.color == naive_packed.color
        and fast_packed.alpha == naive_packed.alpha
        and restore_packed(fast_packed, backend="native")
        == restore_frame_naive(naive_packed)
    )

    for _ in range(warmup):
        _naive_roundtrip(frames)
        _native_roundtrip(frames)

    naive_times: list[float] = []
    fast_times: list[float] = []
    for repeat in range(repeats):
        if repeat % 2 == 0:
            naive_times.append(_time_once(_naive_roundtrip, frames))
            fast_times.append(_time_once(_native_roundtrip, frames))
        else:
            fast_times.append(_time_once(_native_roundtrip, frames))
            naive_times.append(_time_once(_naive_roundtrip, frames))

    naive_median = median(naive_times)
    fast_median = median(fast_times)
    naive_min = min(naive_times)
    fast_min = min(fast_times)
    speedup_median = naive_median / fast_median
    speedup_best = naive_min / fast_min
    gate_passed = correctness and speedup_median >= REQUIRED_SPEEDUP

    return {
        "schema": "rgb565plane-benchmark/v1",
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "compiler": _compiler_version(),
        "backend": fast_packed.backend,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "pixel_count_per_frame": actual_pixels,
        "total_pixels_per_roundtrip": total_pixels,
        "repeats": repeats,
        "warmup": warmup,
        "required_speedup": REQUIRED_SPEEDUP,
        "naive_times_seconds": [round(value, 9) for value in naive_times],
        "fast_times_seconds": [round(value, 9) for value in fast_times],
        "naive_median_seconds": round(naive_median, 9),
        "fast_median_seconds": round(fast_median, 9),
        "naive_min_seconds": round(naive_min, 9),
        "fast_min_seconds": round(fast_min, 9),
        "speedup_median_ratio": round(speedup_median, 6),
        "speedup_best_ratio": round(speedup_best, 6),
        "fast_pixel_roundtrips_per_second": round(total_pixels / fast_median, 3),
        "naive_pixel_roundtrips_per_second": round(total_pixels / naive_median, 3),
        "correctness_passed": correctness,
        "speed_gate_passed": gate_passed,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
