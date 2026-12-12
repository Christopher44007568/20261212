"""Public exception types for quantile regression streaming."""

from __future__ import annotations


class QuantileRegressionError(Exception):
    """Base class for all quantile regression errors."""


class QuantileValidationError(QuantileRegressionError, ValueError):
    """Input shapes, values or quantiles do not satisfy the contract."""


class DuplicateUpdateError(QuantileRegressionError):
    """A sample-quantile identity or batch was already committed."""


class CheckpointError(QuantileRegressionError):
    """A checkpoint is missing, corrupt or incompatible."""
