"""Tests for drift injection and metric parsing logic."""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inject import inject_drift, inject_partial_drift


def make_df(n=100, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "alcohol": rng.normal(13.0, 0.8, n),
        "malic_acid": rng.normal(2.3, 1.1, n),
        "ash": rng.normal(2.4, 0.3, n),
        "flavanoids": rng.normal(2.0, 1.0, n),
        "color_intensity": rng.normal(5.0, 2.3, n),
        "proline": rng.normal(750.0, 315.0, n),
    })


def test_inject_drift_shifts_means():
    df = make_df()
    drifted = inject_drift(df, drift_magnitude=2.0)

    for col in df.columns:
        original_mean = df[col].mean()
        drifted_mean = drifted[col].mean()
        # drifted mean should be meaningfully higher
        assert drifted_mean > original_mean + df[col].std() * 0.5, (
            f"Expected {col} mean to increase, got {original_mean:.3f} → {drifted_mean:.3f}"
        )


def test_inject_drift_preserves_shape():
    df = make_df(80)
    drifted = inject_drift(df)
    assert drifted.shape == df.shape


def test_partial_drift_only_affects_target_cols():
    df = make_df()
    drift_cols = ["alcohol", "proline"]
    drifted = inject_partial_drift(df, cols=drift_cols, drift_magnitude=3.0)

    # drifted columns should have shifted means
    for col in drift_cols:
        assert abs(drifted[col].mean() - df[col].mean()) > df[col].std() * 0.5

    # untouched columns should be ~same
    untouched = [c for c in df.columns if c not in drift_cols]
    for col in untouched:
        assert abs(drifted[col].mean() - df[col].mean()) < df[col].std() * 0.3, (
            f"{col} shouldn't have drifted but did"
        )


def test_inject_drift_zero_magnitude_is_noisy_copy():
    df = make_df()
    drifted = inject_drift(df, drift_magnitude=0.0, seed=7)
    # with 0 magnitude there's still small noise but means should be close
    for col in df.columns:
        diff = abs(drifted[col].mean() - df[col].mean())
        assert diff < df[col].std() * 0.5
