"""Tests for the drift detectors and shared statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftmon.config import MonitorConfig, ProfileConfig
from driftmon.detectors import (
    CategoricalDriftDetector,
    NumericalDriftDetector,
    detect_column,
    get_detector,
)
from driftmon.detectors.base import (
    DriftLevel,
    classify_psi,
    escalate,
    population_stability_index,
)
from driftmon.profiling import ColumnType


@pytest.fixture
def config() -> MonitorConfig:
    return MonitorConfig()


# ---- shared statistics -------------------------------------------------


def test_psi_zero_for_identical_distributions():
    counts = np.array([10, 20, 30, 40])
    assert population_stability_index(counts, counts) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_divergence():
    ref = np.array([40, 30, 20, 10])
    mild = np.array([35, 30, 22, 13])
    severe = np.array([5, 10, 30, 55])
    assert population_stability_index(ref, mild) < population_stability_index(ref, severe)


def test_psi_is_symmetric_in_magnitude():
    a = np.array([50, 30, 20])
    b = np.array([20, 30, 50])
    assert population_stability_index(a, b) == pytest.approx(
        population_stability_index(b, a), rel=1e-9
    )


def test_psi_empty_distribution_is_nan():
    assert np.isnan(population_stability_index(np.array([0, 0]), np.array([1, 2])))


def test_classify_psi_bands():
    t = MonitorConfig().thresholds
    assert classify_psi(0.05, t) is DriftLevel.NONE
    assert classify_psi(0.15, t) is DriftLevel.WARN
    assert classify_psi(0.40, t) is DriftLevel.ALERT


def test_escalate_keeps_more_severe():
    assert escalate(DriftLevel.NONE, DriftLevel.WARN) is DriftLevel.WARN
    assert escalate(DriftLevel.ALERT, DriftLevel.WARN) is DriftLevel.ALERT


# ---- numerical detector ------------------------------------------------


def test_numerical_no_drift_same_distribution(config):
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 2000))
    cur = pd.Series(rng.normal(0, 1, 2000))
    result = NumericalDriftDetector(config).detect("x", ref, cur)
    assert result.level is DriftLevel.NONE
    assert not result.drifted
    assert result.p_value > config.thresholds.alpha
    assert result.statistics["psi"] < config.thresholds.psi_warn


def test_numerical_detects_shifted_mean(config):
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(0, 1, 2000))
    cur = pd.Series(rng.normal(3, 1, 2000))
    result = NumericalDriftDetector(config).detect("x", ref, cur)
    assert result.drifted
    assert result.level is DriftLevel.ALERT
    assert result.p_value < config.thresholds.alpha
    assert result.statistics["wasserstein"] > 1.0


def test_numerical_significant_but_small_psi_escalates_to_warn(config):
    rng = np.random.default_rng(2)
    ref = pd.Series(rng.normal(0, 1, 50000))
    cur = pd.Series(rng.normal(0.05, 1, 50000))
    result = NumericalDriftDetector(config).detect("x", ref, cur)
    # tiny but real shift on a huge sample: KS rejects, PSI stays low
    assert result.p_value < config.thresholds.alpha
    assert result.statistics["psi"] < config.thresholds.psi_warn
    assert result.level is DriftLevel.WARN


def test_numerical_insufficient_data(config):
    result = NumericalDriftDetector(config).detect(
        "x", pd.Series([1.0]), pd.Series([1.0, 2.0])
    )
    assert result.level is DriftLevel.NONE
    assert result.p_value is None
    assert "insufficient" in result.notes[0]


def test_numerical_constant_reference_psi_zero(config):
    ref = pd.Series([5.0] * 100)
    cur = pd.Series([5.0] * 100)
    result = NumericalDriftDetector(config).detect("x", ref, cur)
    assert result.statistics["psi"] == 0.0


# ---- categorical detector ----------------------------------------------


def test_categorical_no_drift(config):
    rng = np.random.default_rng(3)
    cats = ["a", "b", "c", "d"]
    ref = pd.Series(rng.choice(cats, 2000, p=[0.4, 0.3, 0.2, 0.1]))
    cur = pd.Series(rng.choice(cats, 2000, p=[0.4, 0.3, 0.2, 0.1]))
    result = CategoricalDriftDetector(config).detect("c", ref, cur)
    assert not result.drifted
    assert result.level is DriftLevel.NONE
    assert result.p_value > config.thresholds.alpha


def test_categorical_detects_proportion_shift(config):
    rng = np.random.default_rng(4)
    cats = ["a", "b", "c"]
    ref = pd.Series(rng.choice(cats, 2000, p=[0.8, 0.15, 0.05]))
    cur = pd.Series(rng.choice(cats, 2000, p=[0.2, 0.3, 0.5]))
    result = CategoricalDriftDetector(config).detect("c", ref, cur)
    assert result.drifted
    assert result.level is DriftLevel.ALERT
    assert result.p_value < config.thresholds.alpha
    assert 0.0 <= result.statistics["js_distance"] <= 1.0


def test_categorical_new_category_in_current(config):
    ref = pd.Series(["a"] * 100 + ["b"] * 100)
    cur = pd.Series(["a"] * 80 + ["b"] * 80 + ["c"] * 40)
    result = CategoricalDriftDetector(config).detect("c", ref, cur)
    # the unseen category 'c' must be counted, not dropped
    assert result.statistics["n_categories"] == 3
    assert result.drifted


def test_categorical_min_freq_merges_rare_levels():
    cfg = MonitorConfig(profile=ProfileConfig(categorical_min_freq=0.05))
    rare = [f"id_{i}" for i in range(40)]
    ref = pd.Series(["a"] * 100 + ["b"] * 100 + rare)
    cur = pd.Series(["a"] * 100 + ["b"] * 100 + rare)
    result = CategoricalDriftDetector(cfg).detect("c", ref, cur)
    # 40 singleton levels collapse into one "__other__" bucket -> 3 categories
    assert result.statistics["n_categories"] == 3


def test_categorical_insufficient_data(config):
    result = CategoricalDriftDetector(config).detect(
        "c", pd.Series([], dtype=object), pd.Series(["a"])
    )
    assert result.level is DriftLevel.NONE
    assert result.p_value is None


# ---- dispatch ----------------------------------------------------------


def test_get_detector_by_type(config):
    assert isinstance(get_detector(ColumnType.NUMERICAL, config), NumericalDriftDetector)
    assert isinstance(
        get_detector(ColumnType.CATEGORICAL, config), CategoricalDriftDetector
    )


def test_detect_column_dispatches_numerical(config):
    rng = np.random.default_rng(5)
    ref = pd.Series(rng.normal(0, 1, 500))
    cur = pd.Series(rng.normal(0, 1, 500))
    result = detect_column("x", ref, cur, ColumnType.NUMERICAL, config)
    assert result.detector == "numerical"


def test_result_to_dict_is_json_safe(config):
    result = NumericalDriftDetector(config).detect("x", pd.Series([1.0]), pd.Series([2.0]))
    import json

    payload = json.dumps(result.to_dict())
    assert '"column": "x"' in payload
