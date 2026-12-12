"""Cross-correlation lag scan audit package."""

from .confidence import assess_lag
from .errors import CrossLagAuditError, InputValidationError, NativeKernelError, TimeGridError
from .reference import (
    ReferenceLag,
    reference_lag_scan,
    reference_scan_prepared,
    select_reference_best,
)
from .report import LagScanItem, LagScanReport
from .scanner import (
    CrossCorrelationLagSession,
    LagScanSession,
    ScanConfig,
    cross_correlation_lag_scan,
    scan_lags,
)

__version__ = "1.0.0"

__all__ = [
    "CrossCorrelationLagSession",
    "CrossLagAuditError",
    "InputValidationError",
    "LagScanItem",
    "LagScanReport",
    "LagScanSession",
    "NativeKernelError",
    "ReferenceLag",
    "ScanConfig",
    "select_reference_best",
    "TimeGridError",
    "assess_lag",
    "cross_correlation_lag_scan",
    "reference_lag_scan",
    "reference_scan_prepared",
    "scan_lags",
]
