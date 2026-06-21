"""Tests for the distribution overlay plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from driftmon.config import MonitorConfig
from driftmon.detectors import CategoricalDriftDetector, NumericalDriftDetector
from driftmon.plots import (
    figure_to_data_uri,
    figure_to_png_bytes,
    render_column,
    safe_filename,
    save_column_figure,
)


@pytest.fixture
def config() -> MonitorConfig:
    return MonitorConfig()


def _numeric_result(config, ref, cur):
    return NumericalDriftDetector(config).detect("amount", ref, cur)


def _categorical_result(config, ref, cur):
    return CategoricalDriftDetector(config).detect("city", ref, cur)


def test_render_numerical_returns_figure(config):
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 500))
    cur = pd.Series(rng.normal(1, 1, 500))
    result = _numeric_result(config, ref, cur)
    fig = render_column("amount", ref, cur, result)
    assert isinstance(fig, Figure)
    # title carries the column name and the level (rendered left-aligned)
    assert "amount" in fig.axes[0].get_title(loc="left")


def test_render_categorical_returns_figure(config):
    ref = pd.Series(["a"] * 100 + ["b"] * 100)
    cur = pd.Series(["a"] * 60 + ["b"] * 140)
    result = _categorical_result(config, ref, cur)
    fig = render_column("city", ref, cur, result)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1


def test_render_handles_empty_series(config):
    empty = pd.Series([], dtype=float)
    result = _numeric_result(config, pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]))
    fig = render_column("amount", empty, empty, result)
    assert isinstance(fig, Figure)


def test_render_handles_constant_numeric(config):
    ref = pd.Series([5.0] * 100)
    cur = pd.Series([5.0] * 100)
    result = _numeric_result(config, ref, cur)
    fig = render_column("amount", ref, cur, result)
    assert isinstance(fig, Figure)


def test_categorical_collapses_long_tail(config):
    # 50 distinct levels -> plot must fold the tail into a single "other" bar
    ref = pd.Series([f"c{i}" for i in range(50)] * 4)
    cur = pd.Series([f"c{i}" for i in range(50)] * 4)
    result = _categorical_result(config, ref, cur)
    fig = render_column("city", ref, cur, result)
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "other" in labels


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("amount", "amount"),
        ("a/b\\c", "a_b_c"),
        ("col with spaces", "col_with_spaces"),
        ("price ($)", "price"),
        ("___", "column"),
        ("", "column"),
    ],
)
def test_safe_filename_sanitises(raw, expected):
    assert safe_filename(raw) == expected


def test_figure_to_png_bytes_is_png(config):
    result = _numeric_result(config, pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 3.0]))
    fig = render_column("amount", pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 3.0]), result)
    data = figure_to_png_bytes(fig)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_figure_to_data_uri_prefix(config):
    result = _numeric_result(config, pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 3.0]))
    fig = render_column("amount", pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 3.0]), result)
    uri = figure_to_data_uri(fig)
    assert uri.startswith("data:image/png;base64,")
    assert len(uri) > len("data:image/png;base64,")


def test_save_column_figure_writes_png(tmp_path, config):
    ref = pd.Series([1.0, 2.0, 3.0])
    result = _numeric_result(config, ref, ref)
    fig = render_column("a/b", ref, ref, result)
    path = save_column_figure(fig, tmp_path / "figures", "a/b")
    assert path.exists()
    assert path.name == "a_b.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
