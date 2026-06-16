"""Tests for the dataset loader."""

from __future__ import annotations

import pandas as pd
import pytest

from driftmon.io import DataLoadError, load_dataset, load_pair


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


def test_load_csv_roundtrip(tmp_path, frame):
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    pd.testing.assert_frame_equal(loaded, frame)


def test_load_parquet_roundtrip(tmp_path, frame):
    path = tmp_path / "data.parquet"
    frame.to_parquet(path, index=False)
    loaded = load_dataset(path)
    pd.testing.assert_frame_equal(loaded, frame)


def test_load_pair(tmp_path, frame):
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    frame.to_csv(ref, index=False)
    frame.to_csv(cur, index=False)
    a, b = load_pair(ref, cur)
    assert list(a.columns) == list(b.columns) == ["a", "b"]


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="file not found"):
        load_dataset(tmp_path / "nope.csv")


def test_unsupported_suffix_raises(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("{}")
    with pytest.raises(DataLoadError, match="unsupported file type"):
        load_dataset(path)


def test_empty_dataset_raises(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame({"a": []}).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="empty"):
        load_dataset(path)


def test_directory_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not a file"):
        load_dataset(tmp_path)


def test_malformed_parquet_raises(tmp_path):
    path = tmp_path / "broken.parquet"
    path.write_bytes(b"not really parquet")
    with pytest.raises(DataLoadError, match="failed to read"):
        load_dataset(path)
