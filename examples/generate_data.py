"""Generate a synthetic reference/current dataset pair with injected drift.

This is the example dataset used throughout the README and tests. It models a
small credit-scoring style table and deliberately shifts a few columns in the
"current" snapshot so the detectors have something to find:

* ``age``            -> mean shifts up (covariate drift)
* ``income``         -> variance widens
* ``region``         -> category proportions change
* ``device``         -> a new category ("tablet") appears
* ``credit_score``   -> stable (should NOT be flagged)
* ``num_products``   -> stable

Run:
    python examples/generate_data.py --out examples/data --rows 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _make_frame(rng: np.random.Generator, n: int, drift: bool) -> pd.DataFrame:
    """Build one snapshot. When ``drift`` is True, several columns are shifted."""
    age_mean = 45.0 if drift else 38.0
    income_scale = 1.6 if drift else 1.0

    age = rng.normal(age_mean, 11.0, n).clip(18, 90)
    income = rng.lognormal(mean=10.6, sigma=0.45 * income_scale, size=n)
    credit_score = rng.normal(680, 60, n).clip(300, 850)
    num_products = rng.integers(1, 5, n)

    if drift:
        region = rng.choice(
            ["north", "south", "east", "west"], n, p=[0.40, 0.30, 0.20, 0.10]
        )
        device = rng.choice(
            ["mobile", "desktop", "tablet"], n, p=[0.55, 0.30, 0.15]
        )
    else:
        region = rng.choice(
            ["north", "south", "east", "west"], n, p=[0.25, 0.25, 0.25, 0.25]
        )
        device = rng.choice(["mobile", "desktop"], n, p=[0.6, 0.4])

    return pd.DataFrame(
        {
            "age": age.round(1),
            "income": income.round(2),
            "credit_score": credit_score.round(0),
            "num_products": num_products,
            "region": region,
            "device": device,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("examples/data"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    reference = _make_frame(rng, args.rows, drift=False)
    current = _make_frame(rng, args.rows, drift=True)

    ref_path = args.out / "reference.parquet"
    cur_path = args.out / "current.parquet"
    reference.to_parquet(ref_path, index=False)
    current.to_parquet(cur_path, index=False)

    print(f"wrote {ref_path} ({len(reference)} rows)")
    print(f"wrote {cur_path} ({len(current)} rows)")


if __name__ == "__main__":
    main()
