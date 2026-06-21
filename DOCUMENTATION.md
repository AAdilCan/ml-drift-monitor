# Documentation

Deep dive into `ml-drift-monitor`: how it is put together, the reasoning behind
each statistical choice, the results on the example dataset, and the tradeoffs I
made along the way. The [README](README.md) is the short pitch; this is the
document to read if you want to understand or extend the internals.

## 1. Overview

`ml-drift-monitor` compares two snapshots of a tabular dataset — a **reference**
(the training distribution) and a **current** snapshot (recent production data) —
and decides whether the current data has drifted away from the reference. It
works column by column, choosing a numerical or categorical detector per column,
then aggregates the per-column verdicts into a single dataset decision that
drives a process exit code.

The goal is operational: a model trained on the reference data will quietly lose
accuracy if production inputs stop looking like that data. Catching the input
shift is cheaper and earlier than waiting for a labelled drop in model metrics
(labels often arrive late, or never). The tool is deliberately small and
dependency-light — NumPy, pandas, SciPy, Matplotlib, Jinja2, Click — so it runs
anywhere a Python job runs, with no service to stand up.

Three entry points sit on the same pipeline:

* `driftmon report` — print a human-readable per-column table and a verdict.
* `driftmon check` — the CI gate; the exit code encodes the verdict.
* `driftmon html` — render a self-contained HTML report with distribution plots.

## 2. Architecture

```
src/driftmon/
├── config.py          # threshold / profiling dataclasses (the knobs)
├── logging_utils.py   # one place to configure logging
├── io.py              # load + validate CSV/Parquet into DataFrames
├── profiling.py       # column-type inference + reference/current alignment
├── detectors/
│   ├── base.py        # BaseDetector, DriftResult, DriftLevel, PSI, helpers
│   ├── numerical.py   # KS + PSI + Wasserstein
│   ├── categorical.py # Chi-square + PSI + Jensen-Shannon
│   └── __init__.py    # type -> detector dispatch
├── report.py          # aggregate per-column results into a dataset verdict
├── plots.py           # per-column distribution overlay figures (Agg, no pyplot)
├── html.py            # render report.html + metrics.json + figures/
└── cli.py             # Click CLI: report / check / html
```

Data flows in one direction, each layer depending only on the ones below it:

```
files ──io──> DataFrames ──profiling──> aligned schema + column types
                                              │
                                              ▼
                                  detectors (per column)
                                              │
                                              ▼
                                     report (aggregate)
                                              │
                        ┌─────────────────────┼─────────────────────┐
                        ▼                      ▼                     ▼
                  cli: report            cli: check            plots + html
                  (table)                (exit code)          (HTML report)
```

Responsibilities, module by module:

* **`config.py`** — three frozen dataclasses (`DriftThresholds`, `ProfileConfig`,
  `MonitorConfig`) hold every tunable. They validate themselves in
  `__post_init__`, so an invalid threshold combination fails at construction
  rather than producing a nonsensical verdict later.
* **`io.py`** — `load_dataset` infers CSV vs Parquet from the suffix and fails
  fast with a domain-specific `DataLoadError` (missing file, unsupported type,
  unreadable, empty). A bad load upstream would otherwise yield meaningless
  drift numbers downstream.
* **`profiling.py`** — `infer_column_type` decides numerical vs categorical;
  `align_columns` reports which columns are common, reference-only,
  current-only, or type-mismatched. This is pure schema description — it never
  computes drift.
* **`detectors/`** — each detector takes one reference column and one current
  column and returns a `DriftResult` (level, statistics, p-value, counts). The
  `__init__` dispatch maps an inferred `ColumnType` to the right detector.
* **`report.py`** — `build_report` runs every shared column through its detector
  and aggregates the results into a `DriftReport` with a dataset-level verdict.
* **`plots.py` / `html.py`** — the presentation layer: distribution overlays and
  a templated HTML report. They depend on the report, never the other way round.
* **`cli.py`** — argument parsing, configuration assembly, output formatting and
  exit codes. All the user-facing surface, none of the statistics.

## 3. Data

The tool is dataset-agnostic — it works on any pair of CSV/Parquet files that
share columns. For development, testing and the README I ship a synthetic
generator, [`examples/generate_data.py`](examples/generate_data.py), modelling a
small credit-scoring table:

| Column | Type | Behaviour in the "current" snapshot |
|--------|------|--------------------------------------|
| `age` | numerical | mean shifts up 38 → 45 (covariate drift) |
| `income` | numerical | log-normal variance widens (spread drift) |
| `region` | categorical | category proportions change |
| `device` | categorical | a new category (`tablet`) appears |
| `credit_score` | numerical | **stable** — must not be flagged |
| `num_products` | categorical | **stable** — must not be flagged |

Having a ground truth of *which* columns drifted is what makes the example
useful: a correct run flags exactly the first four and leaves the last two
alone. The generated frames are gitignored (`examples/data/`) because they are
deterministic and reproducible — regenerate them with:

```bash
python examples/generate_data.py --out examples/data --rows 5000
```

**Preprocessing.** Detectors operate on observed values only: missing values are
dropped per column before any statistic is computed (`BaseDetector._clean`),
because PSI and KS are about the shape of the observed distribution, not the
missingness rate. Numerical columns are coerced with `pd.to_numeric(...,
errors="coerce")` so a stray non-numeric token is dropped rather than crashing
the run.

## 4. Methodology

### Column-type inference

A column is **categorical** if it is non-numeric (object / category / bool), or
numeric but low-cardinality (≤ `max_unique_for_categorical`, default 20). The
cardinality rule catches encoded categoricals — a 0/1 flag or a handful of
integer codes — that would be misleading to run a KS test on. A column has to be
inferred as the *same* type in both frames to be compared; a type change is
reported as a mismatch and skipped, because there is no single sensible test
across it.

### Numerical detector

Three complementary metrics (`detectors/numerical.py`):

* **Kolmogorov–Smirnov two-sample test** — distribution-free comparison of the
  two empirical CDFs. Its p-value drives the significance decision. KS is
  sensitive to any difference in distribution shape, not just the mean.
* **PSI over quantile bins of the reference** — the headline severity metric.
  Bins come from the reference quantiles so the baseline is split into roughly
  equal-mass buckets; the outer edges are pushed to ±∞ so current values beyond
  the reference range still land in the end bins.
* **Wasserstein (earth-mover) distance** — a scale-aware magnitude of the shift,
  reported as interpretable context. It does not affect the verdict.

### Categorical detector

Over the union of categories seen in either frame (`detectors/categorical.py`):

* **Chi-square test** on the 2×K contingency table of category counts — its
  p-value drives significance. Columns empty across both samples are dropped;
  with fewer than two categories the test is undefined and returns `None`.
* **PSI** over category frequencies — same headline metric as numerical, same
  banding.
* **Jensen–Shannon distance** — a bounded `[0, 1]` symmetric distance between the
  two frequency distributions; escalates the level when it exceeds `js_warn`.

A long tail of rare reference categories can optionally be folded into one
`__other__` bucket (`categorical_min_freq`) so thousands of singleton levels do
not dominate the Chi-square statistic.

### Two-signal decision

For both detectors the level combines **PSI banding** with a **hypothesis test**.
PSI maps to NONE / WARN / ALERT via the configured bands. When the test rejects
"same distribution" at `alpha`, the level is escalated to at least WARN. So a
real shift that is statistically significant but small in PSI (common on very
large samples) still surfaces as a warning rather than being labelled stable.

### Why PSI as the primary metric

PSI is symmetric in magnitude, interpretable, and has widely-used industry bands
(0.1 / 0.25). A raw p-value is a poor severity signal on its own: with enough
rows, *any* tiny difference becomes "significant". Pairing a magnitude metric
(PSI) with a significance test (KS / Chi-square) gives both "how big" and "is it
real", which is what the level encodes.

### Dataset aggregation

`report.py` rolls per-column verdicts into a dataset decision using the **drift
share** — the fraction of compared columns flagged as drifted. When the share
meets `drift_share` (default 0.30) the dataset is drifted. A single ALERT column
also trips the dataset regardless of share, so one severe shift is never diluted
by many stable columns.

### Alternatives considered

* **Adversarial / classifier-based drift** (train a model to tell reference from
  current; drift ≈ its AUC) — powerful for multivariate and interaction drift,
  but heavier, harder to explain per column, and overkill for a lightweight
  gate. The per-column statistical approach is transparent and instantly tells
  you *which* feature moved.
* **KL divergence** instead of PSI / JS — KL is asymmetric and unbounded, and
  undefined on empty bins without smoothing. PSI (numerical/ordinal) and JS
  (categorical, bounded) are friendlier to threshold against.
* **Wasserstein as the verdict driver** — it is scale-dependent (a shift of "1"
  means different things for age vs income), so it is reported as context only,
  not thresholded.

## 5. Results

On the example pair (5,000 rows each, seed-fixed), `driftmon report`:

```
column        type         level  metrics
-----------------------------------------
age           numerical    ALERT  psi=0.393  ks_stat=0.256  wasserstein=6.941     p=9e-145
device        categorical  ALERT  psi=1.833  js_distance=0.286  chi2_stat=841.61  p=1.8e-183
income        numerical    ALERT  psi=0.281  ks_stat=0.122  wasserstein=11901.79  p=8e-33
region        categorical  ALERT  psi=0.262  js_distance=0.214  chi2_stat=618.64  p=9e-134
credit_score  numerical    ok     psi=0.003  ks_stat=0.012  wasserstein=0.973     p=0.851
num_products  categorical  ok     psi=0.001  js_distance=0.012  chi2_stat=1.858   p=0.602

4/6 columns drifted (share=0.67, threshold=0.30, alert=4, warn=0)
verdict: DRIFT DETECTED
```

This matches the ground truth exactly: the four perturbed columns (`age`,
`income`, `region`, `device`) all ALERT, and the two untouched columns
(`credit_score`, `num_products`) stay at NONE with near-zero PSI. The `device`
PSI is very high (1.833) because a brand-new category appeared — the empty
reference bin gets floored at ε, which correctly produces a large PSI.

The `html` command renders the same run with one distribution-overlay card per
column. A pre-built report ships in [`examples/report/`](examples/report/):
[`report.html`](examples/report/report.html), [`metrics.json`](examples/report/metrics.json),
and the figures under [`figures/`](examples/report/figures/). The overlays make
each verdict visual:

![age distribution overlay](examples/report/figures/age.png)

![region distribution overlay](examples/report/figures/region.png)

**Test coverage.** The pytest suite is 81 tests at ~97% line coverage:

| Module | Coverage |
|--------|----------|
| `report.py`, `io.py`, `profiling.py`, `numerical.py`, `logging_utils.py` | 100% |
| `plots.py` | 98% |
| `categorical.py`, `base.py`, `html.py` | 96–97% |
| `cli.py` | 95% |
| **Total** | **~97%** |

The detector tests assert correctness against constructed ground truth — a known
mean shift must ALERT, identical distributions must not, a tiny-but-real shift on
a large sample must escalate to WARN via KS, and the PSI of identical
distributions is exactly 0.

## 6. Tradeoffs & decisions

* **Univariate, per-column drift only.** I test each column independently. This
  is transparent and points straight at the offending feature, but it misses
  *correlation* drift — two columns whose marginals are unchanged but whose joint
  relationship moved. A classifier-based detector would catch that; I judged the
  clarity and zero-config of the per-column approach the better tradeoff for a
  lightweight gate, and noted the multivariate extension in §8.
* **PSI bins from the reference, not the pooled data.** Binning on the reference
  keeps the baseline fixed run-to-run, so the same current data always scores the
  same PSI. Pooled bins would shift with every current snapshot and make scores
  harder to compare over time.
* **ε-flooring empty bins.** PSI is undefined when a bin is empty (`ln(0)`). The
  standard fix is to floor each proportion at a small ε. This makes a brand-new
  category produce a large-but-finite PSI (see `device` above) rather than an
  infinity or a crash — the right behaviour, since a new category *is* drift.
* **Object-oriented Matplotlib, no `pyplot`.** `plots.py` builds figures through
  `Figure` + `FigureCanvasAgg` directly. `pyplot` keeps global state and a GUI
  backend, which is unsafe in a headless job or long-running service; the OO API
  is stateless and headless by default.
* **`report` never fails the build, `check` does.** Reporting is informational
  and shouldn't break a pipeline on its own, so `report` exits 0 (unless you
  opt in with `--fail-on-drift`). `check` is the gate and encodes the verdict in
  its exit code (`0` ok, `1` drift, `2` error). Splitting the two keeps each
  command's contract obvious.
* **Frozen config dataclasses with validation.** Thresholds are immutable and
  self-validating. An impossible combination (`psi_warn ≥ psi_alert`, `alpha`
  outside `(0,1)`) raises at construction, surfaced by the CLI as a usage error,
  rather than silently skewing a verdict.

**Known limitations.** No multivariate / interaction drift. No temporal
weighting — every row counts equally, so a gradual ramp and a sudden jump look
the same. Chi-square assumes adequate expected cell counts; very sparse
categoricals can be unreliable (the `__other__` bucketing mitigates but does not
eliminate this). Thresholds are global, not per-column.

## 7. How to run

```bash
# install (editable, with dev extras)
pip install -e ".[dev]"

# generate the example data
python examples/generate_data.py --out examples/data --rows 5000

# human-readable report
driftmon report -r examples/data/reference.parquet -c examples/data/current.parquet

# CI gate (exit 1 on drift), writing the full report to JSON
driftmon check -r examples/data/reference.parquet -c examples/data/current.parquet --json drift.json

# HTML report with per-column overlays (self-contained by default; --no-embed
# references figures/ by relative path instead)
driftmon html -r examples/data/reference.parquet -c examples/data/current.parquet -o report

# tighten/loosen thresholds without code changes
driftmon check -r ref.csv -c cur.csv --drift-share 0.5 --psi-alert 0.3

# tests
pytest                  # 81 tests
pytest --cov=driftmon   # coverage report
```

Inputs may be `.csv`, `.parquet` or `.pq`; the reader is chosen from the suffix.

## 8. How to extend

* **Add a detector.** Subclass `BaseDetector` in `detectors/`, implement
  `detect(column, reference, current) -> DriftResult`, give it a `name`, and wire
  it into `get_detector` in `detectors/__init__.py`. Reuse
  `classify_psi`/`escalate`/`population_stability_index` from `base.py` so the
  two-signal banding stays consistent.
* **Support a new column type.** Extend `ColumnType` and `infer_column_type` in
  `profiling.py` (e.g. a dedicated datetime detector that tests inter-arrival
  gaps), then add the dispatch branch.
* **Multivariate drift.** Add a module that trains a classifier to separate
  reference from current rows and reports its cross-validated AUC as a
  dataset-level drift score, alongside the per-column table.
* **New input formats.** Add the suffix and reader to `io.load_dataset`
  (e.g. JSON Lines, Feather); the rest of the pipeline is format-agnostic.
* **Alerting.** `DriftReport.to_dict()` is fully JSON-serialisable — feed it to a
  webhook, a Slack message, or a metrics backend from a thin wrapper around
  `build_report`.
* **Reference snapshots.** Point `check` at a versioned reference stored in
  object storage to track drift against a fixed training baseline over time.

## 9. References

* Lin, J. (1991). *Divergence Measures Based on the Shannon Entropy.* IEEE
  Transactions on Information Theory — Jensen–Shannon divergence.
* Population Stability Index — standard credit-risk monitoring metric; common
  bands 0.1 (minor) / 0.25 (major).
* Kolmogorov–Smirnov two-sample test; Pearson's Chi-square test of independence.
* Wasserstein / earth-mover distance for distribution comparison.
* Libraries: [SciPy](https://scipy.org/) (`stats`, `spatial.distance`),
  [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/),
  [Matplotlib](https://matplotlib.org/), [Jinja2](https://jinja.palletsprojects.com/),
  [Click](https://click.palletsprojects.com/).
