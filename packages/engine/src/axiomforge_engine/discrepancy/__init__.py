"""Discrepancy detection and least-squares calibration baseline."""

from axiomforge_engine.discrepancy.detector import (
    DiscrepancyMetrics,
    DiscrepancyReport,
    analyze_discrepancy,
)
from axiomforge_engine.discrepancy.ls_baseline import (
    LeastSquaresCalibrationResult,
    calibrate_least_squares,
)

__all__ = [
    "DiscrepancyMetrics",
    "DiscrepancyReport",
    "LeastSquaresCalibrationResult",
    "analyze_discrepancy",
    "calibrate_least_squares",
]
