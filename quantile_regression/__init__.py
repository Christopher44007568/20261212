"""Deterministic multi-quantile regression loss and checkpointed stream."""

from __future__ import annotations

from ._env import ensure_external_site

ensure_external_site()

from .benchmark import BenchmarkReport, run_benchmark
from .core import (
    DIRECTION_ABOVE_TARGET,
    DIRECTION_BOUNDARY,
    DIRECTION_BELOW_TARGET,
    DIRECTION_STATE_LABELS,
    QuantileLossResult,
    central_high_precision_reference,
    normalize_quantile_inputs,
    quantile_loss_batch,
    quantile_loss_per_sample,
)
from .errors import (
    CheckpointError,
    DuplicateUpdateError,
    QuantileRegressionError,
    QuantileValidationError,
)
from .stream import (
    BatchCommit,
    QuantileBatch,
    QuantileLossStream,
    StreamOutcome,
    load_checkpoint,
)

__version__ = "1.0.0"

__all__ = [
    "BenchmarkReport",
    "BatchCommit",
    "CheckpointError",
    "DIRECTION_ABOVE_TARGET",
    "DIRECTION_BOUNDARY",
    "DIRECTION_BELOW_TARGET",
    "DIRECTION_STATE_LABELS",
    "QuantileBatch",
    "QuantileLossResult",
    "QuantileLossStream",
    "QuantileRegressionError",
    "QuantileValidationError",
    "DuplicateUpdateError",
    "StreamOutcome",
    "central_high_precision_reference",
    "load_checkpoint",
    "normalize_quantile_inputs",
    "quantile_loss_batch",
    "quantile_loss_per_sample",
    "run_benchmark",
]
