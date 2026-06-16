"""Tests for column type inference, profiling and alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftmon.profiling import (
    ColumnType,
    align_columns,
    infer_column_type,
    profile_column,
    profile_dataset,
)


def test_infer_high_cardinality_numeric(sample_frame, profile_config):
    assert infer_column_type(sample_frame["amount"], profile_config) is ColumnType.NUMERICAL


def test_infer_low_cardinality_numeric_is_categorical(sample_frame, profile_config):
    # 0/1 flag has 2 unique values -> categorical despite int dtype
    assert infer_column_type(sample_frame["flag"], profile_config) is ColumnType.CATEGORICAL


def test_infer_object_is_categorical(sample_frame, profile_config):
    assert infer_column_type(sample_frame["city"], profile_config) is ColumnType.CATEGORICAL


def test_infer_bool_is_categorical(sample_frame, profile_config):
    assert infer_column_type(sample_frame["is_active"], profile_config) is ColumnType.CATEGORICAL


def test_cardinality_cutoff_respected(profile_config):
    s = pd.Series(range(profile_config.max_unique_for_categorical + 1))
    assert infer_column_type(s, profile_config) is ColumnType.NUMERICAL
    s_small = pd.Series(range(profile_config.max_unique_for_categorical))
    assert infer_column_type(s_small, profile_config) is ColumnType.CATEGORICAL


def test_profile_column_counts(profile_config):
    s = pd.Series([np.nan, 100.0, 100.0, 200.0] + list(range(50)))
    prof = profile_column(s, "x", profile_config)
    assert prof.name == "x"
    assert prof.n_total == 54
    assert prof.n_missing == 1
    # non-null distinct: 0..49 (50) plus 100 and 200, with one duplicate 100
    assert prof.n_unique == 52
    assert 0 < prof.missing_fraction < 0.02


def test_profile_dataset_keys(sample_frame, profile_config):
    profiles = profile_dataset(sample_frame, profile_config)
    assert set(profiles) == set(sample_frame.columns)


def test_align_identical_schemas(sample_frame, profile_config):
    result = align_columns(sample_frame, sample_frame.copy(), profile_config)
    assert result.common == list(sample_frame.columns)
    assert result.reference_only == []
    assert result.current_only == []
    assert result.dtype_mismatch == []


def test_align_reports_missing_and_new_columns(sample_frame, profile_config):
    current = sample_frame.drop(columns=["city"]).assign(extra=1.0)
    result = align_columns(sample_frame, current, profile_config)
    assert "city" in result.reference_only
    assert "extra" in result.current_only
    assert "city" not in result.common


def test_align_preserves_reference_order(profile_config):
    ref = pd.DataFrame({"c": [1, 2, 3] * 10, "a": [4, 5, 6] * 10, "b": [7, 8, 9] * 10})
    cur = pd.DataFrame({"a": [4, 5, 6] * 10, "b": [7, 8, 9] * 10, "c": [1, 2, 3] * 10})
    result = align_columns(ref, cur, profile_config)
    assert result.common == ["c", "a", "b"]


def test_align_detects_type_mismatch(profile_config):
    # numeric & high cardinality in reference, string in current
    ref = pd.DataFrame({"val": np.arange(100, dtype=float)})
    cur = pd.DataFrame({"val": [f"cat{i % 3}" for i in range(100)]})
    result = align_columns(ref, cur, profile_config)
    assert result.dtype_mismatch == ["val"]
    assert "val" not in result.common
