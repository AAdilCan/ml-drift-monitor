"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftmon.config import ProfileConfig


@pytest.fixture
def profile_config() -> ProfileConfig:
    return ProfileConfig()


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """A small mixed-type frame covering each inference branch."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "amount": rng.normal(100, 15, 200),          # high-cardinality numeric
            "flag": rng.integers(0, 2, 200),             # low-cardinality numeric
            "city": rng.choice(["a", "b", "c"], 200),    # object -> categorical
            "is_active": rng.integers(0, 2, 200).astype(bool),  # bool -> categorical
        }
    )
