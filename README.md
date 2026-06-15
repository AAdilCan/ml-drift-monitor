# ml-drift-monitor

A command-line tool for detecting **data drift** between a reference dataset
(what a model was trained on) and a current/production dataset (what it is now
seeing). It runs the appropriate statistical test per column, summarises the
results, and produces an HTML report. Exit codes are CI-friendly so you can wire
it into a pipeline and fail a build when drift crosses a threshold.

> Status: work in progress. This README is filled in as the project is built
> over the week. See the plan below.

## Why

Models silently degrade when production data drifts away from the training
distribution. I built this to have a dependency-light, scriptable drift check
that doesn't require a hosted monitoring platform — point it at two files and
get a verdict.

## What it measures

| Column type | Tests |
|-------------|-------|
| Numerical   | Kolmogorov–Smirnov test, Population Stability Index (PSI), Wasserstein distance |
| Categorical | Chi-square test, PSI, Jensen–Shannon distance |

A column is flagged using configurable thresholds (p-value `alpha`, PSI bands).
The dataset is reported as drifted when the share of drifted columns exceeds
`drift_share`.

## Quick start

```bash
pip install -e ".[dev]"

# generate the example reference/current pair
python examples/generate_data.py --out examples/data --rows 5000

# (CLI lands on Day 4)
driftmon report examples/data/reference.parquet examples/data/current.parquet
```

## Project plan

- **Day 1** — scaffold, config + logging, synthetic data generator
- **Day 2** — IO layer + column type inference / schema profiling
- **Day 3** — drift detectors (KS, PSI, Chi-square, JS divergence)
- **Day 4** — report aggregation + `driftmon` CLI with CI exit codes
- **Day 5** — HTML report with per-column distribution plots
- **Day 6** — pytest suite, edge cases, refactor
- **Day 7** — full documentation, polished README, example report

## License

MIT
