"""Synthetic drift injection — shifts feature distributions to simulate production decay."""

import numpy as np
import pandas as pd


def inject_drift(df: pd.DataFrame, drift_magnitude: float = 2.0, seed: int = 0) -> pd.DataFrame:
    """Shift numeric feature means by drift_magnitude * std + Gaussian noise."""
    rng = np.random.default_rng(seed)
    feature_cols = [c for c in df.columns if c not in ("target", "prediction")]

    drifted = df.copy()
    for col in feature_cols:
        std = df[col].std()
        shift = drift_magnitude * std
        noise = rng.normal(0, 0.3 * std, size=len(df))
        drifted[col] = df[col] + shift + noise

    return drifted


def inject_partial_drift(df: pd.DataFrame, cols: list, drift_magnitude: float = 2.5, seed: int = 1) -> pd.DataFrame:
    """Drift only a specific subset of columns — more realistic than drifting everything at once."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    for col in cols:
        if col in drifted.columns:
            std = df[col].std()
            noise = rng.normal(drift_magnitude * std, 0.2 * std, size=len(df))
            drifted[col] = df[col] + noise
    return drifted
