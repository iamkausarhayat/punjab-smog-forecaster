"""Shared helpers: data loading, time-based split and metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features_proxy.parquet"

HORIZONS = [6, 24, 48]
GAP = pd.Timedelta(hours=48)  # targets look up to 48h ahead
HIGH_THRESHOLD = 100.0  # ug/m3 on the proxy data; "bad air" cut-off for MAE_high

# name -> (start, end, purge). purge=True stops the period 48h early so its
# targets never reach into the next period.
PERIODS = {
    "train": (None, "2024-10-31 23:00", True),
    "valid": ("2024-11-01 00:00", "2025-02-28 23:00", False),
    "extra": ("2025-03-01 00:00", "2025-10-31 23:00", True),
    "test": ("2025-11-01 00:00", "2026-02-28 23:00", False),
}


def load_features():
    """Load the modelling table with timezone-aware timestamps."""
    df = pd.read_parquet(FEATURES_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def get_period(df, name):
    """Return the rows that belong to one named period."""
    start, end, purge = PERIODS[name]
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df["time"] >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        end_ts = pd.Timestamp(end, tz="UTC")
        if purge:
            end_ts -= GAP
        mask &= df["time"] <= end_ts
    return df[mask]


def score(y_true, y_pred):
    """Return MAE, RMSE, R2 and MAE on high-pollution hours."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    high = y_true >= HIGH_THRESHOLD
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MAE_high": mean_absolute_error(y_true[high], y_pred[high]) if high.any() else np.nan,
    }