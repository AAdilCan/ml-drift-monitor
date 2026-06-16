"""Column type inference, schema profiling and reference/current alignment.

Before any statistical test runs we need to agree on (a) which columns the two
datasets have in common and (b) whether each shared column is numerical or
categorical, so the right detector is dispatched. This module is purely
descriptive — it does not compute drift, only the schema view the detectors
consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd
from pandas.api import types as pdt

from .config import ProfileConfig
from .logging_utils import get_logger

logger = get_logger(__name__)


class ColumnType(str, Enum):
    """How a column is treated by the detectors."""

    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"


@dataclass(frozen=True)
class ColumnProfile:
    """Descriptive summary of a single column."""

    name: str
    dtype: str
    inferred_type: ColumnType
    n_total: int
    n_missing: int
    n_unique: int

    @property
    def missing_fraction(self) -> float:
        return self.n_missing / self.n_total if self.n_total else 0.0


@dataclass(frozen=True)
class AlignmentResult:
    """Outcome of comparing reference and current column sets."""

    common: list[str]
    reference_only: list[str]
    current_only: list[str]
    dtype_mismatch: list[str]
    """Columns present in both but inferred as different types."""


def infer_column_type(series: pd.Series, config: ProfileConfig) -> ColumnType:
    """Decide whether a column should be treated as numerical or categorical.

    A column is categorical if it is non-numeric (object/category/bool), or if
    it is numeric but low-cardinality (at most ``max_unique_for_categorical``
    distinct non-null values). The latter catches encoded categoricals such as
    a 0/1 flag or a small set of integer codes, which would be misleading to
    run a KS test on.

    Args:
        series: The column to classify.
        config: Profiling configuration controlling the cardinality cutoff.

    Returns:
        The inferred :class:`ColumnType`.
    """
    non_null = series.dropna()
    if pdt.is_bool_dtype(series):
        return ColumnType.CATEGORICAL
    if pdt.is_numeric_dtype(series):
        n_unique = non_null.nunique()
        if n_unique <= config.max_unique_for_categorical:
            return ColumnType.CATEGORICAL
        return ColumnType.NUMERICAL
    # object, category, datetime, string -> categorical
    return ColumnType.CATEGORICAL


def profile_column(
    series: pd.Series, name: str, config: ProfileConfig
) -> ColumnProfile:
    """Build a :class:`ColumnProfile` for one column."""
    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        inferred_type=infer_column_type(series, config),
        n_total=len(series),
        n_missing=int(series.isna().sum()),
        n_unique=int(series.dropna().nunique()),
    )


def profile_dataset(
    frame: pd.DataFrame, config: ProfileConfig
) -> dict[str, ColumnProfile]:
    """Profile every column of a frame, keyed by column name."""
    return {
        col: profile_column(frame[col], col, config) for col in frame.columns
    }


def align_columns(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    config: ProfileConfig,
) -> AlignmentResult:
    """Compare the schemas of two frames and report how they line up.

    Column order is preserved from the reference frame so reports are stable.
    Type mismatches (a column inferred numerical in one frame and categorical
    in the other) are reported separately and excluded from ``common`` — there
    is no sensible single test to run across a type change.

    Args:
        reference: The baseline dataset.
        current: The dataset being checked for drift.
        config: Profiling configuration.

    Returns:
        An :class:`AlignmentResult` describing common, reference-only,
        current-only and type-mismatched columns.
    """
    ref_cols = list(reference.columns)
    cur_cols = set(current.columns)

    reference_only = [c for c in ref_cols if c not in cur_cols]
    current_only = [c for c in current.columns if c not in set(ref_cols)]

    common: list[str] = []
    dtype_mismatch: list[str] = []
    for col in ref_cols:
        if col not in cur_cols:
            continue
        ref_type = infer_column_type(reference[col], config)
        cur_type = infer_column_type(current[col], config)
        if ref_type != cur_type:
            dtype_mismatch.append(col)
            logger.warning(
                "column '%s' inferred as %s in reference but %s in current; skipping",
                col,
                ref_type.value,
                cur_type.value,
            )
        else:
            common.append(col)

    if reference_only:
        logger.warning("columns missing from current: %s", reference_only)
    if current_only:
        logger.warning("new columns in current (ignored): %s", current_only)

    return AlignmentResult(
        common=common,
        reference_only=reference_only,
        current_only=current_only,
        dtype_mismatch=dtype_mismatch,
    )
