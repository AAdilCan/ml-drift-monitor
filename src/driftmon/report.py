"""Dataset-level drift aggregation.

The detectors in :mod:`driftmon.detectors` each judge a single column. This
module glues them together: it aligns the two schemas, dispatches every shared
column to the right detector, and rolls the per-column verdicts up into one
dataset-level decision.

The dataset verdict uses the *drift share* — the fraction of compared columns
flagged as drifted. When that share meets ``config.drift_share`` the dataset is
reported as drifted, which is what drives the CLI's exit code. A single severe
column (ALERT) also trips the dataset regardless of share, so a critical shift
in one feature is never diluted away by many stable ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .config import MonitorConfig
from .detectors import DriftLevel, DriftResult, detect_column
from .logging_utils import get_logger
from .profiling import AlignmentResult, ColumnType, align_columns, infer_column_type

logger = get_logger(__name__)


@dataclass(frozen=True)
class DriftReport:
    """Aggregated drift outcome for a reference/current dataset pair."""

    generated_at: str
    n_reference_rows: int
    n_current_rows: int
    column_results: list[DriftResult]
    alignment: AlignmentResult
    drift_share_threshold: float
    dataset_drifted: bool

    @property
    def n_columns_compared(self) -> int:
        return len(self.column_results)

    @property
    def n_drifted(self) -> int:
        return sum(r.drifted for r in self.column_results)

    @property
    def n_alert(self) -> int:
        return sum(r.level is DriftLevel.ALERT for r in self.column_results)

    @property
    def n_warn(self) -> int:
        return sum(r.level is DriftLevel.WARN for r in self.column_results)

    @property
    def drift_share(self) -> float:
        """Observed fraction of compared columns flagged as drifted."""
        if not self.column_results:
            return 0.0
        return self.n_drifted / self.n_columns_compared

    @property
    def drifted_columns(self) -> list[str]:
        return [r.column for r in self.column_results if r.drifted]

    def to_dict(self) -> dict[str, object]:
        """Fully JSON-serialisable view of the report."""
        return {
            "generated_at": self.generated_at,
            "dataset_drifted": self.dataset_drifted,
            "summary": {
                "n_reference_rows": self.n_reference_rows,
                "n_current_rows": self.n_current_rows,
                "n_columns_compared": self.n_columns_compared,
                "n_drifted": self.n_drifted,
                "n_alert": self.n_alert,
                "n_warn": self.n_warn,
                "drift_share": self.drift_share,
                "drift_share_threshold": self.drift_share_threshold,
                "drifted_columns": self.drifted_columns,
            },
            "alignment": {
                "common": list(self.alignment.common),
                "reference_only": list(self.alignment.reference_only),
                "current_only": list(self.alignment.current_only),
                "dtype_mismatch": list(self.alignment.dtype_mismatch),
            },
            "columns": [r.to_dict() for r in self.column_results],
        }


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    config: MonitorConfig | None = None,
) -> DriftReport:
    """Run drift detection across every shared column and aggregate the result.

    Columns are taken in reference order so the report is stable. Only columns
    common to both frames *and* inferred as the same type are tested; columns
    that are reference-only, current-only or have a type mismatch are recorded
    in the alignment section but not scored.

    Args:
        reference: The baseline dataset.
        current: The dataset being checked for drift.
        config: Monitor configuration; defaults are used when omitted.

    Returns:
        A :class:`DriftReport` with per-column results and a dataset verdict.

    Raises:
        ValueError: If the two frames share no comparable columns.
    """
    config = config or MonitorConfig()
    alignment = align_columns(reference, current, config.profile)

    if not alignment.common:
        raise ValueError(
            "reference and current share no comparable columns "
            f"(reference_only={alignment.reference_only}, "
            f"current_only={alignment.current_only}, "
            f"dtype_mismatch={alignment.dtype_mismatch})"
        )

    results: list[DriftResult] = []
    for col in alignment.common:
        col_type: ColumnType = infer_column_type(reference[col], config.profile)
        result = detect_column(col, reference[col], current[col], col_type, config)
        results.append(result)
        logger.debug(
            "%s -> %s (%s)", col, result.level.value, result.detector
        )

    n_drifted = sum(r.drifted for r in results)
    share = n_drifted / len(results) if results else 0.0
    any_alert = any(r.level is DriftLevel.ALERT for r in results)
    dataset_drifted = any_alert or share >= config.drift_share

    return DriftReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        n_reference_rows=len(reference),
        n_current_rows=len(current),
        column_results=results,
        alignment=alignment,
        drift_share_threshold=config.drift_share,
        dataset_drifted=dataset_drifted,
    )
