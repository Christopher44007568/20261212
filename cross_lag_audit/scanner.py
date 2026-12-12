"""High-level scanning API and shard session."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .engine import run_kernel
from .prepare import RawStream, extract_stream, prepare_pair, tag_shard
from .report import LagScanReport, build_report


@dataclass(frozen=True)
class ScanConfig:
    max_lag: int | None = 64
    lag_min: int | None = None
    lag_max: int | None = None
    max_lag_seconds: float | str | Decimal | None = None
    alignment: str = "auto"
    time_unit: str = "s"
    tick_seconds: object | None = None
    duplicate_policy: str = "ordered_occurrence"
    confidence_alpha: float = 0.05
    backend: str = "auto"

    def resolve_range(self, left_count: int, right_count: int, time_mode: bool, tick_seconds: Decimal | None) -> tuple[int, int]:
        if self.lag_min is not None or self.lag_max is not None:
            if self.lag_min is None or self.lag_max is None:
                raise ValueError("lag_min and lag_max must be supplied together")
            lag_min = int(self.lag_min)
            lag_max = int(self.lag_max)
            if lag_min > lag_max:
                raise ValueError("lag_min must be <= lag_max")
            return lag_min, lag_max

        if self.max_lag_seconds is not None:
            if not time_mode or tick_seconds is None:
                raise ValueError("max_lag_seconds requires timestamp input and a common time grid")
            requested_seconds = Decimal(str(self.max_lag_seconds))
            if requested_seconds <= 0:
                raise ValueError("max_lag_seconds must be positive")
            tick_count = math.ceil(float(requested_seconds / tick_seconds))
            return -tick_count, tick_count

        if self.max_lag is None:
            maximum = max(0, min(left_count, right_count) - 1)
            maximum = min(maximum, 64)
        else:
            maximum = int(self.max_lag)
            if maximum < 0:
                raise ValueError("max_lag must be non-negative")
        return -maximum, maximum


def scan_prepared_pair(
    pair,
    config: ScanConfig,
) -> LagScanReport:
    lag_min, lag_max = config.resolve_range(
        left_count=len(pair.left.values),
        right_count=len(pair.right.values),
        time_mode=pair.time_mode,
        tick_seconds=pair.grid.tick_seconds,
    )
    raw_results, backend = run_kernel(
        pair,
        lag_min=lag_min,
        lag_max=lag_max,
        duplicate_policy=config.duplicate_policy,
        backend=config.backend,
    )
    return build_report(
        pair,
        raw_results,
        lag_min=lag_min,
        lag_max=lag_max,
        duplicate_policy=config.duplicate_policy,
        backend=backend,
        alpha=config.confidence_alpha,
    )


def scan_raw_streams(
    left: RawStream,
    right: RawStream,
    config: ScanConfig,
) -> LagScanReport:
    pair = prepare_pair(
        left,
        right,
        alignment=config.alignment,
        time_unit=config.time_unit,
        tick_seconds=config.tick_seconds,
    )
    return scan_prepared_pair(pair, config)


def scan_lags(
    left: Any,
    right: Any,
    *,
    max_lag: int | None = 64,
    lag_min: int | None = None,
    lag_max: int | None = None,
    max_lag_seconds: float | str | Decimal | None = None,
    alignment: str = "auto",
    time_unit: str = "s",
    tick_seconds: object | None = None,
    duplicate_policy: str = "ordered_occurrence",
    confidence_alpha: float = 0.05,
    backend: str = "auto",
) -> LagScanReport:
    """Scan cross-correlation coefficients over an explicit integer lag range.

    With timestamped inputs, lags are coordinates on the inferred common tick
    grid.  With plain value sequences, lags are sample-position offsets.
    """
    config = ScanConfig(
        max_lag=max_lag,
        lag_min=lag_min,
        lag_max=lag_max,
        max_lag_seconds=max_lag_seconds,
        alignment=alignment,
        time_unit=time_unit,
        tick_seconds=tick_seconds,
        duplicate_policy=duplicate_policy,
        confidence_alpha=confidence_alpha,
        backend=backend,
    )
    left_stream = extract_stream(left, "left")
    right_stream = extract_stream(right, "right")
    return scan_raw_streams(left_stream, right_stream, config)


class LagScanSession:
    """Accumulate arbitrary shards and produce one globally aligned report."""

    def __init__(self, **options: Any) -> None:
        self.config = ScanConfig(**options)
        self.left = RawStream(name="left")
        self.right = RawStream(name="right")
        self.shard_count = 0

    def add_shard(
        self,
        left: Any = None,
        right: Any = None,
        *,
        shard_id: str | int | None = None,
    ) -> "LagScanSession":
        shard_label = str(shard_id) if shard_id is not None else f"shard-{self.shard_count:04d}"
        if left is not None:
            left_stream = extract_stream(left, "left")
            tag_shard(left_stream, shard_label)
            self.left.observations.extend(left_stream.observations)
        if right is not None:
            right_stream = extract_stream(right, "right")
            tag_shard(right_stream, shard_label)
            self.right.observations.extend(right_stream.observations)
        self.shard_count += 1
        return self

    def add_left_shard(self, left: Any, *, shard_id: str | int | None = None) -> "LagScanSession":
        return self.add_shard(left=left, shard_id=shard_id)

    def add_right_shard(self, right: Any, *, shard_id: str | int | None = None) -> "LagScanSession":
        return self.add_shard(right=right, shard_id=shard_id)

    def merge(self, other: "LagScanSession") -> "LagScanSession":
        self.left.observations.extend(other.left.observations)
        self.right.observations.extend(other.right.observations)
        self.shard_count += other.shard_count
        return self

    def finish(self) -> LagScanReport:
        return scan_raw_streams(self.left, self.right, self.config)


# Descriptive aliases for callers that prefer the domain term.
cross_correlation_lag_scan = scan_lags
CrossCorrelationLagSession = LagScanSession
