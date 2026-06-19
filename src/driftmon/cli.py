"""Command-line interface for the drift monitor.

Two commands sit on top of the same pipeline:

* ``driftmon report`` — run drift detection and print a human-readable summary
  (and optionally a machine-readable JSON dump). Always exits 0 unless an input
  fails to load; reporting should not break a pipeline on its own.
* ``driftmon check`` — the CI gate. Same detection, but the process exit code
  encodes the verdict: ``0`` no drift, ``1`` drift detected, ``2`` an error
  (bad path, unreadable file, no comparable columns). Drop it into a job and
  the job fails when production data has drifted.

Thresholds are exposed as options so a run can be tightened or loosened without
editing code, e.g. ``--drift-share 0.5 --psi-alert 0.3``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
import pandas as pd

from . import __version__
from .config import DriftThresholds, MonitorConfig, ProfileConfig
from .detectors import DriftLevel
from .html import build_html_report
from .io import DataLoadError, load_dataset
from .logging_utils import setup_logging
from .report import DriftReport, build_report

# Process exit codes used by the `check` command (and on load errors).
EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_ERROR = 2

_LEVEL_LABEL = {
    DriftLevel.NONE: "ok",
    DriftLevel.WARN: "WARN",
    DriftLevel.ALERT: "ALERT",
}


def _build_config(
    alpha: float,
    psi_warn: float,
    psi_alert: float,
    drift_share: float,
    n_bins: int,
) -> MonitorConfig:
    """Assemble a :class:`MonitorConfig` from CLI option values.

    Raises:
        click.BadParameter: If a threshold combination is invalid.
    """
    try:
        thresholds = DriftThresholds(
            alpha=alpha, psi_warn=psi_warn, psi_alert=psi_alert
        )
        profile = ProfileConfig(n_bins=n_bins)
        return MonitorConfig(
            thresholds=thresholds, profile=profile, drift_share=drift_share
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def _load_frames(
    reference: Path, current: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both datasets, mapping any load failure to exit code 2."""
    try:
        return load_dataset(reference), load_dataset(current)
    except DataLoadError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(EXIT_ERROR)


def _report_from_frames(
    reference: pd.DataFrame, current: pd.DataFrame, config: MonitorConfig
) -> DriftReport:
    """Build the report, mapping a no-comparable-columns failure to exit code 2."""
    try:
        return build_report(reference, current, config)
    except ValueError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(EXIT_ERROR)


def _load_report(
    reference: Path,
    current: Path,
    config: MonitorConfig,
) -> DriftReport:
    """Load both datasets and build the drift report, mapping failures to exit 2."""
    ref, cur = _load_frames(reference, current)
    return _report_from_frames(ref, cur, config)


def _print_summary(report: DriftReport) -> None:
    """Print the per-column table and dataset verdict to stdout."""
    width = max((len(r.column) for r in report.column_results), default=6)
    header = f"{'column':<{width}}  {'type':<11}  {'level':<5}  metrics"
    click.echo(header)
    click.echo("-" * len(header))
    for r in sorted(report.column_results, key=lambda x: (-x.level.rank, x.column)):
        metrics = _format_metrics(r.statistics, r.p_value)
        label = _LEVEL_LABEL[r.level]
        line = f"{r.column:<{width}}  {r.column_type.value:<11}  {label:<5}  {metrics}"
        click.echo(_colour(line, r.level))

    al = report.alignment
    if al.reference_only:
        click.echo(f"\nmissing from current: {', '.join(al.reference_only)}")
    if al.current_only:
        click.echo(f"new in current (ignored): {', '.join(al.current_only)}")
    if al.dtype_mismatch:
        click.echo(f"type mismatch (skipped): {', '.join(al.dtype_mismatch)}")

    verdict = "DRIFT DETECTED" if report.dataset_drifted else "no drift"
    click.echo(
        f"\n{report.n_drifted}/{report.n_columns_compared} columns drifted "
        f"(share={report.drift_share:.2f}, threshold={report.drift_share_threshold:.2f}, "
        f"alert={report.n_alert}, warn={report.n_warn})"
    )
    click.echo(
        _colour(
            f"verdict: {verdict}",
            DriftLevel.ALERT if report.dataset_drifted else DriftLevel.NONE,
        )
    )


def _format_metrics(statistics: dict[str, float], p_value: Optional[float]) -> str:
    """Render a compact, ordered metric string for the summary table."""
    parts: list[str] = []
    for key in ("psi", "ks_stat", "js_distance", "chi2_stat", "wasserstein"):
        if key in statistics and statistics[key] == statistics[key]:  # not NaN
            parts.append(f"{key}={statistics[key]:.3f}")
    if p_value is not None and p_value == p_value:
        parts.append(f"p={p_value:.3g}")
    return "  ".join(parts) if parts else "-"


def _colour(text: str, level: DriftLevel) -> str:
    """Tint a line by severity (no-op when stdout is not a TTY)."""
    colour = {
        DriftLevel.NONE: None,
        DriftLevel.WARN: "yellow",
        DriftLevel.ALERT: "red",
    }[level]
    return click.style(text, fg=colour) if colour else text


def _write_json(report: DriftReport, destination: str) -> None:
    """Write the report JSON to ``destination`` ('-' means stdout)."""
    payload = json.dumps(report.to_dict(), indent=2)
    if destination == "-":
        click.echo(payload)
    else:
        Path(destination).write_text(payload, encoding="utf-8")
        click.echo(f"wrote {destination}", err=True)


# --- shared option decorators -------------------------------------------------


def _io_options(func):
    func = click.option(
        "-r",
        "--reference",
        required=True,
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Baseline dataset (csv/parquet).",
    )(func)
    func = click.option(
        "-c",
        "--current",
        required=True,
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="Dataset to check for drift (csv/parquet).",
    )(func)
    return func


def _threshold_options(func):
    func = click.option(
        "--alpha", default=0.05, show_default=True,
        help="Significance level for KS/Chi-square tests.",
    )(func)
    func = click.option(
        "--psi-warn", default=0.10, show_default=True,
        help="PSI threshold for a WARN.",
    )(func)
    func = click.option(
        "--psi-alert", default=0.25, show_default=True,
        help="PSI threshold for an ALERT.",
    )(func)
    func = click.option(
        "--drift-share", default=0.30, show_default=True,
        help="Fraction of drifted columns that trips the dataset verdict.",
    )(func)
    func = click.option(
        "--bins", "n_bins", default=10, show_default=True,
        help="Quantile bins for numerical PSI.",
    )(func)
    func = click.option("-v", "--verbose", is_flag=True, help="Debug logging.")(func)
    return func


# --- commands -----------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="driftmon")
def cli() -> None:
    """Detect data drift between a reference and a current dataset."""


@cli.command()
@_io_options
@_threshold_options
@click.option(
    "--json",
    "json_out",
    default=None,
    help="Write the full report as JSON to this path ('-' for stdout).",
)
@click.option(
    "--fail-on-drift",
    is_flag=True,
    help="Exit 1 when drift is detected (off by default for `report`).",
)
def report(
    reference: Path,
    current: Path,
    alpha: float,
    psi_warn: float,
    psi_alert: float,
    drift_share: float,
    n_bins: int,
    verbose: bool,
    json_out: Optional[str],
    fail_on_drift: bool,
) -> None:
    """Run drift detection and print a human-readable summary."""
    setup_logging(verbose)
    config = _build_config(alpha, psi_warn, psi_alert, drift_share, n_bins)
    rep = _load_report(reference, current, config)

    _print_summary(rep)
    if json_out is not None:
        _write_json(rep, json_out)

    if fail_on_drift and rep.dataset_drifted:
        sys.exit(EXIT_DRIFT)


@cli.command()
@_io_options
@_threshold_options
@click.option(
    "--json",
    "json_out",
    default=None,
    help="Write the full report as JSON to this path ('-' for stdout).",
)
@click.option("--quiet", is_flag=True, help="Print only the one-line verdict.")
def check(
    reference: Path,
    current: Path,
    alpha: float,
    psi_warn: float,
    psi_alert: float,
    drift_share: float,
    n_bins: int,
    verbose: bool,
    json_out: Optional[str],
    quiet: bool,
) -> None:
    """CI gate: exit 1 on drift, 0 otherwise, 2 on error."""
    setup_logging(verbose)
    config = _build_config(alpha, psi_warn, psi_alert, drift_share, n_bins)
    rep = _load_report(reference, current, config)

    if json_out is not None:
        _write_json(rep, json_out)

    if quiet:
        verdict = "drift" if rep.dataset_drifted else "ok"
        click.echo(
            f"{verdict}: {rep.n_drifted}/{rep.n_columns_compared} columns "
            f"(share={rep.drift_share:.2f})"
        )
    else:
        _print_summary(rep)

    sys.exit(EXIT_DRIFT if rep.dataset_drifted else EXIT_OK)


@cli.command()
@_io_options
@_threshold_options
@click.option(
    "-o",
    "--output",
    "output_dir",
    default="drift_report",
    show_default=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory for report.html, metrics.json and figures/.",
)
@click.option(
    "--no-embed",
    "embed",
    flag_value=False,
    default=True,
    help="Reference figures/*.png by relative path instead of inlining them.",
)
@click.option(
    "--fail-on-drift",
    is_flag=True,
    help="Exit 1 when drift is detected (off by default).",
)
def html(
    reference: Path,
    current: Path,
    alpha: float,
    psi_warn: float,
    psi_alert: float,
    drift_share: float,
    n_bins: int,
    verbose: bool,
    output_dir: Path,
    embed: bool,
    fail_on_drift: bool,
) -> None:
    """Render an HTML report with per-column distribution overlays."""
    setup_logging(verbose)
    config = _build_config(alpha, psi_warn, psi_alert, drift_share, n_bins)
    ref_df, cur_df = _load_frames(reference, current)
    rep = _report_from_frames(ref_df, cur_df, config)

    paths = build_html_report(rep, ref_df, cur_df, output_dir, config, embed=embed)
    verdict = "DRIFT DETECTED" if rep.dataset_drifted else "no drift"
    click.echo(_colour(f"verdict: {verdict}", DriftLevel.ALERT if rep.dataset_drifted else DriftLevel.NONE))
    click.echo(f"wrote {paths.html}")
    click.echo(f"wrote {paths.metrics}")
    click.echo(f"wrote {len(paths.figure_paths)} figures to {paths.figures_dir}")

    if fail_on_drift and rep.dataset_drifted:
        sys.exit(EXIT_DRIFT)


if __name__ == "__main__":
    cli()
