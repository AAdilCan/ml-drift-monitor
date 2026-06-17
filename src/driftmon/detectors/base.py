"""Detector interface and shared result types.

A detector compares one reference column against the matching current column
and returns a :class:`DriftResult`. Each detector owns a single statistical
view (numerical vs categorical); the dispatch in :mod:`driftmon.detectors`
picks the right one from a column's inferred type.

The drift decision combines two signals:

* **PSI banding** — the Population Stability Index maps to a NONE/WARN/ALERT
  level via :class:`~driftmon.config.DriftThresholds`. PSI is the primary
  metric because it is symmetric in magnitude and interpretable.
* **A hypothesis test** (KS for numerical, Chi-square for categorical) — when
  it rejects "same distribution" at ``alpha`` we escalate the level to at
  least WARN, so a statistically significant shift is never silently labelled
  NONE even if its PSI is modest.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from ..config import DriftThresholds, MonitorConfig
from ..profiling import ColumnType


class DriftLevel(str, Enum):
    """Severity of the drift detected on a column."""

    NONE = "none"
    WARN = "warn"
    ALERT = "alert"

    @property
    def rank(self) -> int:
        return {"none": 0, "warn": 1, "alert": 2}[self.value]


@dataclass(frozen=True)
class DriftResult:
    """Outcome of running a detector on a single column."""

    column: str
    column_type: ColumnType
    detector: str
    level: DriftLevel
    statistics: dict[str, float]
    """All metrics the detector computed, e.g. ``{"psi": .., "ks_stat": ..}``."""
    p_value: Optional[float]
    n_reference: int
    n_current: int
    notes: list[str] = field(default_factory=list)

    @property
    def drifted(self) -> bool:
        return self.level is not DriftLevel.NONE

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable view used by the report and CLI layers."""
        return {
            "column": self.column,
            "column_type": self.column_type.value,
            "detector": self.detector,
            "level": self.level.value,
            "drifted": self.drifted,
            "p_value": _json_float(self.p_value),
            "statistics": {k: _json_float(v) for k, v in self.statistics.items()},
            "n_reference": self.n_reference,
            "n_current": self.n_current,
            "notes": list(self.notes),
        }


def _json_float(value: Optional[float]) -> Optional[float]:
    """Coerce NaN/inf to ``None`` so the result survives ``json.dumps``."""
    if value is None:
        return None
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def classify_psi(psi: float, thresholds: DriftThresholds) -> DriftLevel:
    """Map a PSI value onto a :class:`DriftLevel` using the configured bands."""
    if math.isnan(psi):
        return DriftLevel.NONE
    if psi >= thresholds.psi_alert:
        return DriftLevel.ALERT
    if psi >= thresholds.psi_warn:
        return DriftLevel.WARN
    return DriftLevel.NONE


def escalate(level: DriftLevel, floor: DriftLevel) -> DriftLevel:
    """Return whichever of ``level``/``floor`` is the more severe."""
    return level if level.rank >= floor.rank else floor


def population_stability_index(
    reference_counts: np.ndarray,
    current_counts: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """Population Stability Index between two binned distributions.

    ``PSI = sum_i (c_i - r_i) * ln(c_i / r_i)`` where ``r``/``c`` are the
    reference/current proportions per bin. Empty bins are floored at
    ``epsilon`` to keep the logarithm finite, which is the standard practical
    fix for the otherwise-undefined ``ln(0)`` term.

    Args:
        reference_counts: Per-bin counts from the reference distribution.
        current_counts: Per-bin counts from the current distribution.
        epsilon: Lower bound applied to each proportion.

    Returns:
        The PSI as a non-negative float (0.0 for identical distributions).
    """
    ref = np.asarray(reference_counts, dtype=float)
    cur = np.asarray(current_counts, dtype=float)
    if ref.shape != cur.shape:
        raise ValueError("reference and current counts must have the same length")
    ref_total = ref.sum()
    cur_total = cur.sum()
    if ref_total == 0 or cur_total == 0:
        return float("nan")
    ref_pct = np.clip(ref / ref_total, epsilon, None)
    cur_pct = np.clip(cur / cur_total, epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class BaseDetector(ABC):
    """Common interface implemented by the per-type detectors."""

    name: str = "base"

    def __init__(self, config: Optional[MonitorConfig] = None) -> None:
        self.config = config or MonitorConfig()

    @property
    def thresholds(self) -> DriftThresholds:
        return self.config.thresholds

    @abstractmethod
    def detect(self, column: str, reference: pd.Series, current: pd.Series) -> DriftResult:
        """Compare ``reference`` against ``current`` for one column."""

    @staticmethod
    def _clean(series: pd.Series) -> pd.Series:
        """Drop missing values; drift on observed values only."""
        return series.dropna()

    def _empty_result(
        self,
        column: str,
        column_type: ColumnType,
        n_reference: int,
        n_current: int,
        note: str,
    ) -> DriftResult:
        """Result used when a column has too little data to test."""
        return DriftResult(
            column=column,
            column_type=column_type,
            detector=self.name,
            level=DriftLevel.NONE,
            statistics={},
            p_value=None,
            n_reference=n_reference,
            n_current=n_current,
            notes=[note],
        )
