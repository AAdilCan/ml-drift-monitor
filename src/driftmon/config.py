"""Configuration objects controlling drift detection thresholds and behaviour.

Thresholds are deliberately conservative defaults drawn from common industry
practice:

* PSI < 0.1   -> no significant shift
* 0.1 <= PSI < 0.25 -> moderate shift, worth investigating
* PSI >= 0.25 -> major shift

For statistical tests (KS, Chi-square) we flag drift when the p-value falls
below ``alpha`` (default 0.05), i.e. the null hypothesis "same distribution"
is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DriftThresholds:
    """Decision thresholds shared by the detectors."""

    alpha: float = 0.05
    """Significance level for hypothesis tests (KS, Chi-square)."""

    psi_warn: float = 0.10
    """PSI value above which a column is considered moderately drifted."""

    psi_alert: float = 0.25
    """PSI value above which a column is considered severely drifted."""

    js_warn: float = 0.10
    """Jensen-Shannon distance above which a categorical column warns."""

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.psi_warn <= 0 or self.psi_alert <= self.psi_warn:
            raise ValueError("require 0 < psi_warn < psi_alert")


@dataclass(frozen=True)
class ProfileConfig:
    """Controls how columns are profiled and binned."""

    n_bins: int = 10
    """Number of quantile bins used for PSI on numerical columns."""

    max_unique_for_categorical: int = 20
    """A non-numeric or low-cardinality column with at most this many unique
    values is treated as categorical."""

    categorical_min_freq: float = 0.0
    """Categories below this relative frequency are merged into an 'other'
    bucket before computing categorical drift (0 disables merging)."""


@dataclass(frozen=True)
class MonitorConfig:
    """Top-level configuration passed through the pipeline."""

    thresholds: DriftThresholds = field(default_factory=DriftThresholds)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    drift_share: float = 0.30
    """Fraction of drifted columns above which the *dataset* is reported as
    drifted (drives the CLI exit code)."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.drift_share <= 1.0:
            raise ValueError(f"drift_share must be in [0, 1], got {self.drift_share}")
