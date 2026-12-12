"""Exact weighted isotonic regression with recoverable segment identities."""

from .pava import (
    MonotonicFit,
    Segment,
    Violation,
    WeightSource,
    fit_monotonic,
    predict_segments,
)
from .session import MonotonicCalibrationSession

__version__ = "1.0.0"

__all__ = [
    "MonotonicCalibrationSession",
    "MonotonicFit",
    "Segment",
    "Violation",
    "WeightSource",
    "fit_monotonic",
    "predict_segments",
    "__version__",
]
