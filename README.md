# ml-drift-monitor

A command-line tool for detecting **data drift** between a reference dataset
(what a model was trained on) and a current/production dataset (what it is now
seeing). It picks the right statistical test per column, rolls the per-column
verdicts up into one dataset decision, and can emit a self-contained HTML
report. Exit codes are CI-friendly, so you can drop it into a pipeline and fail
the build when production data drifts.

No hosted platform, no account, no heavy dependencies — point it at two files
and get a verdict.

## Why

Models degrade silently when production data drifts away from the training
distribution: the code still runs, the predictions are still numbers, but the
inputs no longer look like what the model learned from. I built this to have a
scriptable, dependency-light drift check I can run on a schedule or wire into
CI, instead of reaching for a full monitoring stack.

## What it measures

Each shared column is classified as numerical or categorical and routed to the
matching detector:

| Column type | Tests |
|-------------|-------|
| Numerical   | Kolmogorov–Smirnov test, Population Stability Index (PSI), Wasserstein distance |
| Categorical | Chi-square test, PSI, Jensen–Shannon distance |

PSI is the headline severity metric (`<0.1` stable, `0.1–0.25` warn, `≥0.25`
alert). A hypothesis test that rejects "same distribution" at `alpha` escalates
a column to at least WARN, so a statistically significant shift is never labelled
stable just because its PSI is modest. The **dataset** is reported as drifted
when the share of drifted columns exceeds `--drift-share`, or when any single
column hits ALERT — one critical feature shift is never diluted away by many
stable ones.

## Install

```bash
git clone https://github.com/AAdilCan/ml-drift-monitor.git
cd ml-drift-monitor
pip install -e ".[dev]"
```

## Quick start

```bash
# generate the example reference/current pair (drift injected into 4 of 6 columns)
python examples/generate_data.py --out examples/data --rows 5000

# human-readable summary
driftmon report -r examples/data/reference.parquet -c examples/data/current.parquet

# CI gate: exit 1 on drift, 0 if clean, 2 on error
driftmon check -r examples/data/reference.parquet -c examples/data/current.parquet

# self-contained HTML report with per-column distribution overlays
driftmon html -r examples/data/reference.parquet -c examples/data/current.parquet -o report
```

CSV works the same way — the format is inferred from the file suffix
(`.csv`, `.parquet`, `.pq`).

## Example results

Running `driftmon report` on the example pair, where the generator shifts four
columns and leaves two stable:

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

The detectors flag exactly the four columns the generator perturbed and leave
the two stable ones alone. The `html` command renders one distribution-overlay
card per column — the reference (blue) and current (orange) distributions on
shared axes, so you can see *what* changed, not just the PSI number:

![age distribution overlay](examples/report/figures/age.png)
![region distribution overlay](examples/report/figures/region.png)

A full rendered report (HTML + figures + `metrics.json`) lives under
[`examples/report/`](examples/report/).

## Using it in CI

`check` returns `1` when the dataset has drifted, so a drift gate is one line:

```yaml
# .github/workflows/drift.yml (excerpt)
- name: data drift gate
  run: |
    driftmon check \
      -r data/reference.parquet \
      -c data/current.parquet \
      --drift-share 0.3 --psi-alert 0.25 \
      --json drift.json
```

The job fails when production data has drifted; `drift.json` is the full
machine-readable report for archival.

## Configuration

Thresholds are CLI options, so a run can be tightened or loosened without
touching code:

| Option | Default | Meaning |
|--------|---------|---------|
| `--alpha` | `0.05` | significance level for KS / Chi-square |
| `--psi-warn` | `0.10` | PSI for a WARN |
| `--psi-alert` | `0.25` | PSI for an ALERT |
| `--drift-share` | `0.30` | drifted-column fraction that trips the dataset verdict |
| `--bins` | `10` | quantile bins for numerical PSI |

Run `driftmon -h` (or `driftmon <command> -h`) for the full list.

## Tests

```bash
pytest                       # 81 tests
pytest --cov=driftmon        # ~97% line coverage
```

The suite covers the PSI/JS math, KS and Chi-square on known drift-vs-no-drift
samples, schema inference and alignment, the report aggregation logic, the
plot/HTML renderers, and every CLI exit code.

## Documentation

[`DOCUMENTATION.md`](DOCUMENTATION.md) is the deep dive — architecture, the
methodology behind each metric, results, engineering tradeoffs and how to
extend the tool.

## License

MIT
