"""Per-column drift detectors and type-based dispatch."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..config import MonitorConfig
from ..profiling import ColumnType
from .base import (
    BaseDetector,
    DriftLevel,
    DriftResult,
    classify_psi,
    escalate,
    population_stability_index,
)
from .categorical import CategoricalDriftDetector
from .numerical import NumericalDriftDetector

__all__ = [
    "BaseDetector",
    "DriftLevel",
    "DriftResult",
    "NumericalDriftDetector",
    "CategoricalDriftDetector",
    "classify_psi",
    "escalate",
    "population_stability_index",
    "get_detector",
    "detect_column",
]


def get_detector(
    column_type: ColumnType, config: Optional[MonitorConfig] = None
) -> BaseDetector:
    """Return the detector matching an inferred column type."""
    if column_type is ColumnType.NUMERICAL:
        return NumericalDriftDetector(config)
    if column_type is ColumnType.CATEGORICAL:
        return CategoricalDriftDetector(config)
    raise ValueError(f"no detector for column type {column_type!r}")


def detect_column(
    column: str,
    reference: pd.Series,
    current: pd.Series,
    column_type: ColumnType,
    config: Optional[MonitorConfig] = None,
) -> DriftResult:
    """Dispatch a single column to the detector for its inferred type."""
    return get_detector(column_type, config).detect(column, reference, current)
