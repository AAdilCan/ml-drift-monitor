"""Render a :class:`~driftmon.report.DriftReport` to a standalone HTML report.

The report layer produces the verdict and per-column metrics; this module turns
that — plus the raw frames, which it needs to draw distribution overlays — into
a single shareable artifact:

* ``report.html`` — summary table, schema-alignment notes and one distribution
  card per column, rendered from a Jinja2 template.
* ``metrics.json`` — the machine-readable :meth:`DriftReport.to_dict` payload,
  so the same run feeds both a human reviewer and a downstream job.
* ``figures/<column>.png`` — the overlay plots as standalone images.

By default the figures are base64-embedded into the HTML so the file is fully
self-contained (drop it into a CI artifact store and it renders anywhere). Pass
``embed=False`` to reference the ``figures/`` PNGs by relative path instead,
which keeps the HTML small when the images are served alongside it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from . import __version__
from .config import MonitorConfig
from .detectors import DriftResult
from .plots import (
    figure_to_data_uri,
    render_column,
    safe_filename,
    save_column_figure,
)
from .report import DriftReport

_FIGURES_DIRNAME = "figures"

# Human labels and render order for the metric chips on each column card.
_METRIC_LABELS = {
    "psi": "PSI",
    "ks_stat": "KS",
    "wasserstein": "Wasserstein",
    "js_distance": "JS dist",
    "chi2_stat": "χ²",
    "n_categories": "categories",
}
_METRIC_ORDER = ("psi", "ks_stat", "js_distance", "chi2_stat", "wasserstein", "n_categories")


@dataclass(frozen=True)
class HtmlReportPaths:
    """Filesystem paths produced by :func:`build_html_report`."""

    html: Path
    metrics: Path
    figures_dir: Path
    figure_paths: dict[str, Path]


def build_html_report(
    report: DriftReport,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: Path | str,
    config: Optional[MonitorConfig] = None,
    *,
    embed: bool = True,
) -> HtmlReportPaths:
    """Write an HTML report, metrics JSON and figures for a drift run.

    Args:
        report: The aggregated drift report to render.
        reference: Baseline frame (source of the reference distributions).
        current: Current frame (source of the current distributions).
        output_dir: Directory to create and write all artifacts into.
        config: Monitor configuration; used for the histogram bin count.
        embed: Inline the figures as base64 (self-contained HTML) when True,
            otherwise reference the ``figures/`` PNGs by relative path.

    Returns:
        The paths of every artifact written.
    """
    config = config or MonitorConfig()
    out = Path(output_dir)
    figures_dir = out / _FIGURES_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    n_bins = config.profile.n_bins * 3  # finer than PSI bins for a readable shape

    figure_paths: dict[str, Path] = {}
    columns_ctx: list[dict[str, object]] = []
    # Render the cards in severity order so the worst offenders are at the top.
    ordered = sorted(report.column_results, key=lambda r: (-r.level.rank, r.column))
    for result in ordered:
        fig = render_column(
            result.column,
            reference[result.column],
            current[result.column],
            result,
            n_bins=n_bins,
        )
        figure_paths[result.column] = save_column_figure(fig, figures_dir, result.column)
        if embed:
            image_src = figure_to_data_uri(fig)
        else:
            image_src = f"{_FIGURES_DIRNAME}/{safe_filename(result.column)}.png"
        columns_ctx.append(_column_context(result, image_src))

    payload = report.to_dict()
    context = {
        "generated_at": report.generated_at,
        "dataset_drifted": report.dataset_drifted,
        "summary": payload["summary"],
        "alignment": payload["alignment"],
        "has_alignment_notes": any(
            payload["alignment"][k]
            for k in ("reference_only", "current_only", "dtype_mismatch")
        ),
        "columns": columns_ctx,
        "version": __version__,
    }

    html = _environment().get_template("report.html.j2").render(**context)
    html_path = out / "report.html"
    html_path.write_text(html, encoding="utf-8")

    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return HtmlReportPaths(
        html=html_path,
        metrics=metrics_path,
        figures_dir=figures_dir,
        figure_paths=figure_paths,
    )


def _environment() -> Environment:
    """Jinja2 environment loading templates packaged with driftmon."""
    return Environment(
        loader=PackageLoader("driftmon", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _column_context(result: DriftResult, image_src: str) -> dict[str, object]:
    """Build the per-column template context, including formatted metrics."""
    stats = result.statistics
    psi = stats.get("psi")
    return {
        "column": result.column,
        "column_type": result.column_type.value,
        "level": result.level.value,
        "notes": list(result.notes),
        "image_src": image_src,
        "psi_display": _fmt(psi),
        "p_display": _fmt(result.p_value, sig=True),
        "extra_display": _key_metric(result),
        "metric_pairs": _metric_pairs(result),
    }


def _key_metric(result: DriftResult) -> str:
    """The single most informative secondary metric for the summary table."""
    stats = result.statistics
    if "ks_stat" in stats:
        return f"KS {_fmt(stats['ks_stat'])}"
    if "js_distance" in stats:
        return f"JS {_fmt(stats['js_distance'])}"
    return "—"


def _metric_pairs(result: DriftResult) -> list[tuple[str, str]]:
    """(label, value) chips for every metric the detector reported, in order."""
    pairs: list[tuple[str, str]] = []
    for key in _METRIC_ORDER:
        if key not in result.statistics:
            continue
        value = result.statistics[key]
        if value != value:  # NaN
            continue
        if key == "n_categories":
            pairs.append((_METRIC_LABELS[key], str(int(value))))
        else:
            pairs.append((_METRIC_LABELS[key], _fmt(value)))
    if result.p_value is not None and result.p_value == result.p_value:
        pairs.append(("p-value", _fmt(result.p_value, sig=True)))
    pairs.append(("n ref/cur", f"{result.n_reference}/{result.n_current}"))
    return pairs


def _fmt(value: Optional[float], sig: bool = False) -> str:
    """Format a metric for display, with an em dash for missing values."""
    if value is None or value != value:  # None or NaN
        return "—"
    return f"{value:.3g}" if sig else f"{value:.3f}"
