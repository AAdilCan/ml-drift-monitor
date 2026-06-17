"""Drift detection for numerical columns.

Three complementary metrics are computed:

* **Kolmogorov-Smirnov two-sample test** — distribution-free test on the
  empirical CDFs; its p-value drives the significance decision.
* **PSI** over quantile bins of the reference — the headline severity metric.
* **Wasserstein (earth-mover) distance** — reported as an interpretable,
  scale-aware magnitude of the shift; it does not affect the verdict but is
  useful context in the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..profiling import ColumnType
from .base import (
    BaseDetector,
    DriftLevel,
    DriftResult,
    classify_psi,
    escalate,
    population_stability_index,
)

_MIN_SAMPLES = 2


class NumericalDriftDetector(BaseDetector):
    """KS-test + PSI + Wasserstein distance for continuous columns."""

    name = "numerical"

    def detect(self, column: str, reference: pd.Series, current: pd.Series) -> DriftResult:
        ref = pd.to_numeric(self._clean(reference), errors="coerce").dropna()
        cur = pd.to_numeric(self._clean(current), errors="coerce").dropna()

        if len(ref) < _MIN_SAMPLES or len(cur) < _MIN_SAMPLES:
            return self._empty_result(
                column,
                ColumnType.NUMERICAL,
                len(ref),
                len(cur),
                "insufficient non-null samples to test",
            )

        ref_arr = ref.to_numpy(dtype=float)
        cur_arr = cur.to_numpy(dtype=float)

        ks = stats.ks_2samp(ref_arr, cur_arr)
        psi = self._psi(ref_arr, cur_arr)
        wasserstein = float(stats.wasserstein_distance(ref_arr, cur_arr))

        level = classify_psi(psi, self.thresholds)
        notes: list[str] = []
        if ks.pvalue < self.thresholds.alpha:
            level = escalate(level, DriftLevel.WARN)
            notes.append(f"KS rejects H0 at alpha={self.thresholds.alpha}")

        return DriftResult(
            column=column,
            column_type=ColumnType.NUMERICAL,
            detector=self.name,
            level=level,
            statistics={
                "psi": psi,
                "ks_stat": float(ks.statistic),
                "wasserstein": wasserstein,
            },
            p_value=float(ks.pvalue),
            n_reference=len(ref),
            n_current=len(cur),
            notes=notes,
        )

    def _psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """PSI using quantile bin edges derived from the reference sample.

        Bins come from the reference so the baseline is divided into roughly
        equal-mass buckets; the outer edges are pushed to +/-inf so current
        values beyond the reference range still fall into the end bins. A
        (near-)constant reference collapses to a single bin and yields a PSI
        of 0 — there is no distribution to drift from.
        """
        n_bins = self.config.profile.n_bins
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(reference, quantiles))
        if edges.size < 2:
            return 0.0
        edges = edges.astype(float)
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(reference, bins=edges)
        cur_counts, _ = np.histogram(current, bins=edges)
        return population_stability_index(ref_counts, cur_counts)
