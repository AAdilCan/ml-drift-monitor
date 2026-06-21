"""Tests for the HTML report builder."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from driftmon.config import MonitorConfig
from driftmon.html import build_html_report
from driftmon.report import build_report


@pytest.fixture
def config() -> MonitorConfig:
    return MonitorConfig()


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(
        {
            "amount": rng.normal(100, 15, 1000),
            "city": rng.choice(["a", "b", "c"], 1000),
        }
    )
    cur = pd.DataFrame(
        {
            "amount": rng.normal(108, 15, 1000),
            "city": rng.choice(["a", "b", "c"], 1000, p=[0.6, 0.3, 0.1]),
        }
    )
    return ref, cur


def test_build_writes_all_artifacts(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    paths = build_html_report(report, ref, cur, tmp_path / "out", config)
    assert paths.html.exists()
    assert paths.metrics.exists()
    assert paths.figures_dir.is_dir()
    # one figure per compared column, always written to disk
    assert set(paths.figure_paths) == {"amount", "city"}
    for fig_path in paths.figure_paths.values():
        assert fig_path.exists()


def test_html_contains_summary_and_columns(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    paths = build_html_report(report, ref, cur, tmp_path / "out", config)
    html = paths.html.read_text(encoding="utf-8")
    assert "amount" in html
    assert "city" in html
    verdict = "DRIFT" if report.dataset_drifted else "no drift"
    assert verdict.lower() in html.lower()


def test_metrics_json_matches_report_to_dict(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    paths = build_html_report(report, ref, cur, tmp_path / "out", config)
    written = json.loads(paths.metrics.read_text(encoding="utf-8"))
    assert written == report.to_dict()


def test_embed_inlines_figures(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    paths = build_html_report(report, ref, cur, tmp_path / "out", config, embed=True)
    html = paths.html.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    # figures are still saved to disk even when embedded
    assert all(p.exists() for p in paths.figure_paths.values())


def test_no_embed_references_relative_paths(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    paths = build_html_report(report, ref, cur, tmp_path / "out", config, embed=False)
    html = paths.html.read_text(encoding="utf-8")
    assert "figures/" in html
    assert "data:image/png;base64," not in html


def test_no_embed_html_is_smaller(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    embedded = build_html_report(report, ref, cur, tmp_path / "embed", config, embed=True)
    linked = build_html_report(report, ref, cur, tmp_path / "linked", config, embed=False)
    assert linked.html.stat().st_size < embedded.html.stat().st_size


def test_creates_output_directory(tmp_path, config, frames):
    ref, cur = frames
    report = build_report(ref, cur, config)
    target = tmp_path / "nested" / "report"
    assert not target.exists()
    build_html_report(report, ref, cur, target, config)
    assert (target / "report.html").exists()
