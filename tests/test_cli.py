"""Tests for the click CLI and its exit codes."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from driftmon.cli import EXIT_DRIFT, EXIT_ERROR, EXIT_OK, cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _write_pair(tmp_path, ref: pd.DataFrame, cur: pd.DataFrame):
    ref_path = tmp_path / "reference.csv"
    cur_path = tmp_path / "current.csv"
    ref.to_csv(ref_path, index=False)
    cur.to_csv(cur_path, index=False)
    return ref_path, cur_path


@pytest.fixture
def no_drift_pair(tmp_path):
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"amount": rng.normal(100, 15, 2000), "city": rng.choice(["a", "b"], 2000)})
    cur = pd.DataFrame({"amount": rng.normal(100, 15, 2000), "city": rng.choice(["a", "b"], 2000)})
    return _write_pair(tmp_path, ref, cur)


@pytest.fixture
def drift_pair(tmp_path):
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"amount": rng.normal(100, 15, 2000), "score": rng.normal(0, 1, 2000)})
    cur = pd.DataFrame({"amount": rng.normal(140, 15, 2000), "score": rng.normal(4, 1, 2000)})
    return _write_pair(tmp_path, ref, cur)


def test_version(runner):
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == EXIT_OK
    assert "driftmon" in result.output


def test_report_exits_zero_even_with_drift(runner, drift_pair):
    ref, cur = drift_pair
    result = runner.invoke(cli, ["report", "-r", str(ref), "-c", str(cur)])
    assert result.exit_code == EXIT_OK
    assert "DRIFT DETECTED" in result.output


def test_report_fail_on_drift_exits_one(runner, drift_pair):
    ref, cur = drift_pair
    result = runner.invoke(cli, ["report", "-r", str(ref), "-c", str(cur), "--fail-on-drift"])
    assert result.exit_code == EXIT_DRIFT


def test_check_no_drift_exits_zero(runner, no_drift_pair):
    ref, cur = no_drift_pair
    result = runner.invoke(cli, ["check", "-r", str(ref), "-c", str(cur)])
    assert result.exit_code == EXIT_OK


def test_check_drift_exits_one(runner, drift_pair):
    ref, cur = drift_pair
    result = runner.invoke(cli, ["check", "-r", str(ref), "-c", str(cur)])
    assert result.exit_code == EXIT_DRIFT


def test_check_quiet_prints_single_line(runner, drift_pair):
    ref, cur = drift_pair
    result = runner.invoke(cli, ["check", "-r", str(ref), "-c", str(cur), "--quiet"])
    assert result.exit_code == EXIT_DRIFT
    assert result.output.strip().startswith("drift:")


def test_missing_file_exits_two(runner, tmp_path, no_drift_pair):
    ref, _ = no_drift_pair
    # click validates -c exists before our code runs -> usage error (exit 2)
    result = runner.invoke(cli, ["check", "-r", str(ref), "-c", str(tmp_path / "nope.csv")])
    assert result.exit_code == EXIT_ERROR


def test_no_comparable_columns_exits_two(runner, tmp_path):
    ref = pd.DataFrame({"a": np.arange(100, dtype=float)})
    cur = pd.DataFrame({"b": np.arange(100, dtype=float)})
    ref_path, cur_path = _write_pair(tmp_path, ref, cur)
    result = runner.invoke(cli, ["check", "-r", str(ref_path), "-c", str(cur_path)])
    assert result.exit_code == EXIT_ERROR
    assert "no comparable columns" in result.output


def test_invalid_threshold_is_usage_error(runner, no_drift_pair):
    ref, cur = no_drift_pair
    result = runner.invoke(
        cli, ["check", "-r", str(ref), "-c", str(cur), "--psi-warn", "0.5", "--psi-alert", "0.1"]
    )
    assert result.exit_code == EXIT_ERROR  # click.BadParameter


def test_json_output_to_stdout(runner, drift_pair):
    ref, cur = drift_pair
    result = runner.invoke(cli, ["report", "-r", str(ref), "-c", str(cur), "--json", "-"])
    assert result.exit_code == EXIT_OK
    # the report summary precedes the JSON; locate and parse the JSON object
    start = result.output.index("{")
    payload = json.loads(result.output[start:])
    assert payload["dataset_drifted"] is True
    assert "columns" in payload


def test_json_output_to_file(runner, tmp_path, drift_pair):
    ref, cur = drift_pair
    out = tmp_path / "report.json"
    result = runner.invoke(
        cli, ["check", "-r", str(ref), "-c", str(cur), "--json", str(out)]
    )
    assert result.exit_code == EXIT_DRIFT
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["n_columns_compared"] == 2


def test_html_command_writes_report(runner, tmp_path, drift_pair):
    ref, cur = drift_pair
    out = tmp_path / "drift_report"
    result = runner.invoke(cli, ["html", "-r", str(ref), "-c", str(cur), "-o", str(out)])
    assert result.exit_code == EXIT_OK
    assert (out / "report.html").exists()
    assert (out / "metrics.json").exists()
    assert (out / "figures").is_dir()


def test_html_fail_on_drift_exits_one(runner, tmp_path, drift_pair):
    ref, cur = drift_pair
    out = tmp_path / "drift_report"
    result = runner.invoke(
        cli, ["html", "-r", str(ref), "-c", str(cur), "-o", str(out), "--fail-on-drift"]
    )
    assert result.exit_code == EXIT_DRIFT
