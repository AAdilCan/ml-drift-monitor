"""Drift detection for categorical columns.

Metrics computed over the union of categories seen in either dataset:

* **Chi-square test of independence** on the 2xK contingency table of
  category counts — its p-value drives the significance decision.
* **PSI** over category frequencies — the headline severity metric, computed
  the same way as for numerical bins.
* **Jensen-Shannon distance** — a bounded ([0, 1]) symmetric distance between
  the two frequency distributions; escalates the level when it exceeds
  ``js_warn``.

Rare reference categories can optionally be merged into an ``"__other__"``
bucket (``ProfileConfig.categorical_min_freq``) so a long tail of singleton
levels does not dominate the Chi-square statistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from ..profiling import ColumnType
from .base import (
    BaseDetector,
    DriftLevel,
    DriftResult,
    classify_psi,
    escalate,
    population_stability_index,
)

_OTHER = "__other__"


class CategoricalDriftDetector(BaseDetector):
    """Chi-square + PSI + Jensen-Shannon distance for discrete columns."""

    name = "categorical"

    def detect(self, column: str, reference: pd.Series, current: pd.Series) -> DriftResult:
        ref = self._clean(reference).astype("object")
        cur = self._clean(current).astype("object")

        if len(ref) == 0 or len(cur) == 0:
            return self._empty_result(
                column,
                ColumnType.CATEGORICAL,
                len(ref),
                len(cur),
                "insufficient non-null samples to test",
            )

        ref_counts, cur_counts = self._aligned_counts(ref, cur)

        psi = population_stability_index(ref_counts.to_numpy(), cur_counts.to_numpy())
        js = self._jensen_shannon(ref_counts.to_numpy(), cur_counts.to_numpy())
        p_value, chi2 = self._chi_square(ref_counts.to_numpy(), cur_counts.to_numpy())

        level = classify_psi(psi, self.thresholds)
        notes: list[str] = []
        if js >= self.thresholds.js_warn:
            level = escalate(level, DriftLevel.WARN)
            notes.append(f"JS distance {js:.3f} >= js_warn={self.thresholds.js_warn}")
        if p_value is not None and p_value < self.thresholds.alpha:
            level = escalate(level, DriftLevel.WARN)
            notes.append(f"Chi-square rejects H0 at alpha={self.thresholds.alpha}")

        statistics = {"psi": psi, "js_distance": js, "n_categories": float(len(ref_counts))}
        if chi2 is not None:
            statistics["chi2_stat"] = chi2

        return DriftResult(
            column=column,
            column_type=ColumnType.CATEGORICAL,
            detector=self.name,
            level=level,
            statistics=statistics,
            p_value=p_value,
            n_reference=int(len(ref)),
            n_current=int(len(cur)),
            notes=notes,
        )

    def _aligned_counts(
        self, reference: pd.Series, current: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        """Count categories over the shared index of all observed levels.

        Both series are reindexed onto the sorted union of categories (missing
        levels -> 0) so the PSI/JS/Chi-square inputs line up element-wise.
        Optionally folds rare reference categories into a single bucket.
        """
        min_freq = self.config.profile.categorical_min_freq
        if min_freq > 0:
            ref_freq = reference.value_counts(normalize=True)
            keep = set(ref_freq[ref_freq >= min_freq].index)
            reference = reference.where(reference.isin(keep), _OTHER)
            current = current.where(current.isin(keep), _OTHER)

        categories = sorted(set(reference.unique()) | set(current.unique()), key=str)
        ref_counts = reference.value_counts().reindex(categories, fill_value=0)
        cur_counts = current.value_counts().reindex(categories, fill_value=0)
        return ref_counts, cur_counts

    @staticmethod
    def _jensen_shannon(reference_counts: np.ndarray, current_counts: np.ndarray) -> float:
        """Jensen-Shannon distance (base 2) between two count vectors."""
        ref = reference_counts.astype(float)
        cur = current_counts.astype(float)
        if ref.sum() == 0 or cur.sum() == 0:
            return float("nan")
        return float(jensenshannon(ref, cur, base=2))

    @staticmethod
    def _chi_square(
        reference_counts: np.ndarray, current_counts: np.ndarray
    ) -> tuple[float | None, float | None]:
        """Chi-square test on the 2xK contingency table.

        Returns ``(p_value, statistic)``. Columns that are empty across both
        samples are dropped; if fewer than two categories remain the test is
        undefined and ``(None, None)`` is returned.
        """
        table = np.vstack([reference_counts, current_counts]).astype(float)
        keep = table.sum(axis=0) > 0
        table = table[:, keep]
        if table.shape[1] < 2:
            return None, None
        chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
        return float(p_value), float(chi2)
