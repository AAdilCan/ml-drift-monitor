"""Per-column distribution overlay plots for the HTML report.

Each compared column gets one figure that overlays the reference and current
distributions so a reader can see *what* changed, not just the PSI number:

* **numerical** — translucent overlaid histograms (shared bin edges) with the
  two means marked, so a location or spread shift is obvious.
* **categorical** — grouped bars of per-category relative frequency over the
  union of observed levels (long tails folded into an ``other`` bucket).

The plots are rendered through the Agg canvas via the object-oriented
:class:`~matplotlib.figure.Figure` API rather than ``pyplot``. That keeps the
module free of global state, so it is safe to call in-process (e.g. from a
long-running service) and headless without a configured display.
"""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .detectors import DriftLevel, DriftResult
from .profiling import ColumnType

# Reference vs current get a fixed palette so colour means the same thing in
# every figure; level colours match the HTML severity badges.
_REFERENCE_COLOR = "#3b6ea5"
_CURRENT_COLOR = "#d9822b"
_LEVEL_COLOR = {
    DriftLevel.NONE: "#3c9d4e",
    DriftLevel.WARN: "#d9a514",
    DriftLevel.ALERT: "#cc3b3b",
}

# Categorical plots collapse rare levels so a few hundred singleton categories
# do not produce an unreadable forest of bars.
_MAX_CATEGORIES = 15
_OTHER_LABEL = "other"

_FIG_SIZE = (7.0, 3.4)
_FIG_DPI = 110


def render_column(
    column: str,
    reference: pd.Series,
    current: pd.Series,
    result: DriftResult,
    n_bins: int = 30,
) -> Figure:
    """Render the distribution overlay for one column.

    Dispatches on the detector's inferred column type. The figure title carries
    the severity level so a plot is self-describing when viewed on its own.

    Args:
        column: Column name (used in the title).
        reference: Baseline values for the column.
        current: Current values for the column.
        result: The column's drift result (type, level, metrics).
        n_bins: Histogram bin count for numerical columns.

    Returns:
        A matplotlib :class:`~matplotlib.figure.Figure`; the caller owns it.
    """
    fig = Figure(figsize=_FIG_SIZE, dpi=_FIG_DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if result.column_type is ColumnType.NUMERICAL:
        _plot_numerical(ax, reference, current, n_bins)
    else:
        _plot_categorical(ax, reference, current)

    accent = _LEVEL_COLOR[result.level]
    ax.set_title(
        f"{column}  ·  {result.level.value.upper()}",
        color=accent,
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    # Only draw a legend when something labelled was actually plotted; the
    # empty-column placeholder has no artists and would warn otherwise.
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def _plot_numerical(
    ax, reference: pd.Series, current: pd.Series, n_bins: int
) -> None:
    """Overlay reference/current histograms on shared, robust bin edges."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if ref.size == 0 and cur.size == 0:
        _empty(ax)
        return

    combined = np.concatenate([ref, cur]) if cur.size else ref
    # Clip the edges to the 0.5/99.5 percentiles so a few outliers do not
    # squash the bulk of both distributions into one bin.
    lo, hi = np.percentile(combined, [0.5, 99.5])
    if lo == hi:
        lo, hi = combined.min(), combined.max()
    if lo == hi:  # genuinely constant column
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, n_bins + 1)

    ax.hist(ref, bins=edges, density=True, alpha=0.55,
            color=_REFERENCE_COLOR, label="reference")
    ax.hist(cur, bins=edges, density=True, alpha=0.55,
            color=_CURRENT_COLOR, label="current")
    if ref.size:
        ax.axvline(ref.mean(), color=_REFERENCE_COLOR, lw=1.4, ls="--")
    if cur.size:
        ax.axvline(cur.mean(), color=_CURRENT_COLOR, lw=1.4, ls="--")
    ax.set_ylabel("density", fontsize=9)


def _plot_categorical(ax, reference: pd.Series, current: pd.Series) -> None:
    """Grouped bars of relative frequency over the union of top categories."""
    ref = reference.dropna().astype("object")
    cur = current.dropna().astype("object")
    if ref.empty and cur.empty:
        _empty(ax)
        return

    ref_freq = ref.value_counts(normalize=True)
    cur_freq = cur.value_counts(normalize=True)

    # Rank categories by their largest share in either dataset and keep the top
    # N; everything else is summed into a single "other" bar.
    combined = ref_freq.add(cur_freq, fill_value=0.0).sort_values(ascending=False)
    top = list(combined.index[:_MAX_CATEGORIES])
    tail = list(combined.index[_MAX_CATEGORIES:])

    labels = [str(c) for c in top]
    ref_vals = [float(ref_freq.get(c, 0.0)) for c in top]
    cur_vals = [float(cur_freq.get(c, 0.0)) for c in top]
    if tail:
        labels.append(_OTHER_LABEL)
        ref_vals.append(float(sum(ref_freq.get(c, 0.0) for c in tail)))
        cur_vals.append(float(sum(cur_freq.get(c, 0.0) for c in tail)))

    x = np.arange(len(labels))
    width = 0.4
    ax.bar(x - width / 2, ref_vals, width, color=_REFERENCE_COLOR,
           alpha=0.85, label="reference")
    ax.bar(x + width / 2, cur_vals, width, color=_CURRENT_COLOR,
           alpha=0.85, label="current")
    ax.set_xticks(x)
    rotation = 40 if max((len(s) for s in labels), default=0) > 4 else 0
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_ylabel("relative frequency", fontsize=9)


def _empty(ax) -> None:
    """Placeholder used when a column has no plottable values."""
    ax.text(0.5, 0.5, "no data to plot", ha="center", va="center",
            transform=ax.transAxes, color="#888888", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def figure_to_png_bytes(fig: Figure) -> bytes:
    """Serialise a figure to PNG bytes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    return buffer.getvalue()


def figure_to_data_uri(fig: Figure) -> str:
    """Encode a figure as a base64 ``data:`` URI for inline HTML embedding."""
    encoded = base64.b64encode(figure_to_png_bytes(fig)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def safe_filename(column: str) -> str:
    """Turn an arbitrary column name into a filesystem-safe figure stem."""
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", column).strip("_")
    return cleaned or "column"


def save_column_figure(fig: Figure, directory: Path, column: str) -> Path:
    """Write a figure to ``directory`` as ``<safe-column>.png`` and close it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{safe_filename(column)}.png"
    fig.savefig(path, format="png", bbox_inches="tight")
    return path
