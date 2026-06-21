"""Tests for dataset-level drift aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftmon.config import MonitorConfig, ProfileConfig
from driftmon.detectors import DriftLevel
from driftmon.report import DriftReport, build_report


@pytest.fixture
def config() -> MonitorConfig:
    return MonitorConfig()


def _frame(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    """A mixed-type frame; ``shift`` moves the numeric columns to induce drift."""
    return pd.DataFrame(
        {
            "amount": rng.normal(100 + shift, 15, n),
            "score": rng.normal(0 + shift, 1, n),
            "city": rng.choice(["a", "b", "c"], n),
        }
    )


def test_no_drift_when_distributions_match(config):
    rng = np.random.default_rng(0)
    ref = _frame(rng, 2000)
    cur = _frame(rng, 2000)
    report = build_report(ref, cur, config)
    assert not report.dataset_drifted
    assert report.n_drifted == 0
    assert report.drift_share == 0.0
    assert report.drifted_columns == []


def test_alert_column_trips_dataset_regardless_of_share(config):
    rng = np.random.default_rng(1)
    ref = _frame(rng, 2000)
    cur = _frame(rng, 2000)
    # shove a single numeric column hard so it ALERTs while the rest are stable
    cur["amount"] = cur["amount"] + 80
    report = build_report(ref, cur, config)
    assert report.n_alert >= 1
    # only 1 of 3 columns drifted -> share 0.33; verdict driven by the ALERT
    assert report.dataset_drifted


def test_drift_share_threshold_drives_verdict():
    rng = np.random.default_rng(2)
    ref = _frame(rng, 4000)
    cur = ref.copy()
    # nudge exactly one of the three columns; the other two are identical copies
    # so sampling noise can't drift them -> observed drift share is exactly 1/3
    cur["score"] = cur["score"] + 0.5
    report_lenient = build_report(ref, cur, MonitorConfig(drift_share=0.3))
    report_strict = build_report(ref, cur, MonitorConfig(drift_share=0.6))
    assert report_lenient.n_drifted == 1
    assert report_lenient.dataset_drifted
    # a higher share threshold only trips on a single ALERT; a moderate shift
    # warns rather than alerts, so the strict run stays clean
    if report_strict.n_alert == 0:
        assert not report_strict.dataset_drifted


def test_columns_taken_in_reference_order(config):
    rng = np.random.default_rng(3)
    ref = _frame(rng, 500)
    cur = _frame(rng, 500)[["city", "score", "amount"]]  # reordered
    report = build_report(ref, cur, config)
    assert [r.column for r in report.column_results] == ["amount", "score", "city"]


def test_alignment_records_uncompared_columns(config):
    rng = np.random.default_rng(4)
    ref = _frame(rng, 500)
    cur = _frame(rng, 500).drop(columns=["city"]).assign(extra=1.0)
    report = build_report(ref, cur, config)
    assert "city" in report.alignment.reference_only
    assert "extra" in report.alignment.current_only
    assert "city" not in [r.column for r in report.column_results]


def test_no_comparable_columns_raises(config):
    ref = pd.DataFrame({"a": np.arange(100, dtype=float)})
    cur = pd.DataFrame({"b": np.arange(100, dtype=float)})
    with pytest.raises(ValueError, match="no comparable columns"):
        build_report(ref, cur, config)


def test_report_to_dict_is_json_serialisable(config):
    import json

    rng = np.random.default_rng(5)
    ref = _frame(rng, 800)
    cur = _frame(rng, 800, shift=0.5)
    report = build_report(ref, cur, config)
    payload = json.dumps(report.to_dict())
    parsed = json.loads(payload)
    assert parsed["summary"]["n_columns_compared"] == 3
    assert set(parsed["alignment"]) == {
        "common",
        "reference_only",
        "current_only",
        "dtype_mismatch",
    }
    assert len(parsed["columns"]) == 3


def test_drift_share_counts_match_columns(config):
    rng = np.random.default_rng(6)
    ref = _frame(rng, 1500)
    cur = _frame(rng, 1500, shift=0.6)
    report = build_report(ref, cur, config)
    expected_share = report.n_drifted / report.n_columns_compared
    assert report.drift_share == pytest.approx(expected_share)
    assert report.n_drifted == len(report.drifted_columns)


def test_empty_report_properties_are_safe():
    # construct a degenerate report directly to exercise the no-column guards
    from driftmon.profiling import AlignmentResult

    report = DriftReport(
        generated_at="2024-01-01T00:00:00+00:00",
        n_reference_rows=0,
        n_current_rows=0,
        column_results=[],
        alignment=AlignmentResult([], [], [], []),
        drift_share_threshold=0.3,
        dataset_drifted=False,
    )
    assert report.drift_share == 0.0
    assert report.n_columns_compared == 0
    assert report.to_dict()["summary"]["drifted_columns"] == []
