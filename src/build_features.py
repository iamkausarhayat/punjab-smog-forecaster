"""Build the modelling table from the Open-Meteo history (proxy data).

Each row is one city-hour. Features only use information available at that
hour (past values); targets are the PM2.5 value 6, 24 and 48 hours ahead.

Output: data/processed/features_proxy.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "raw" / "openmeteo_history.parquet"
OUTPUT = ROOT / "data" / "processed" / "features_proxy.parquet"

TARGET_COL = "model_pm2_5"  # change to the real sensor column later
PM10_COL = "model_pm10"
HORIZONS = [6, 24, 48]
LAGS = [1, 3, 6, 12, 24, 48]
ROLL_WINDOWS = [6, 24]
WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
    "boundary_layer_height",  # left as NaN where the source has a gap
]


def build_city(city, g):
    """Create features and targets for one city."""
    g = g.sort_values("time").set_index("time")
    gaps = g.index.to_series().diff().dropna()
    assert (gaps == pd.Timedelta("1h")).all(), f"{city}: hourly series has gaps"

    y = g[TARGET_COL]
    out = pd.DataFrame(index=g.index)
    out["city"] = city
    out["pm25_now"] = y
    out["pm10_now"] = g[PM10_COL]

    # Past values of PM2.5 (shift(+n) looks backwards, so there is no leakage)
    for lag in LAGS:
        out[f"pm25_lag_{lag}h"] = y.shift(lag)
    for window in ROLL_WINDOWS:
        out[f"pm25_roll_mean_{window}h"] = y.rolling(window).mean()
        out[f"pm25_roll_std_{window}h"] = y.rolling(window).std()
    out["pm25_change_3h"] = y - y.shift(3)

    # Weather at the current hour and short-term changes
    for col in WEATHER_COLS:
        out[col] = g[col]
    out["pressure_change_3h"] = g["surface_pressure"] - g["surface_pressure"].shift(3)
    out["temp_change_3h"] = g["temperature_2m"] - g["temperature_2m"].shift(3)

    # Wind direction is circular (359 degrees is close to 1 degree)
    rad = np.deg2rad(g["wind_direction_10m"])
    out["wind_dir_sin"] = np.sin(rad)
    out["wind_dir_cos"] = np.cos(rad)

    # Calendar features in local time (Pakistan), encoded as sin/cos
    local = g.index.tz_convert("Asia/Karachi")
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * local.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * local.month / 12)
    # Weather at the target hour (in production this comes from a forecast API).
    # In this proxy setup it is the actual weather, i.e. a "perfect forecast".
    future_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "surface_pressure",
        "boundary_layer_height",
        "precipitation",
        "cloud_cover",
    ]
    for h in HORIZONS:
        for col in future_cols:
            out[f"wx_{col}_in_{h}h"] = g[col].shift(-h)
        future_rad = np.deg2rad(g["wind_direction_10m"].shift(-h))
        out[f"wx_wind_dir_sin_in_{h}h"] = np.sin(future_rad)
        out[f"wx_wind_dir_cos_in_{h}h"] = np.cos(future_rad)
    # Targets: PM2.5 in the future (shift(-n) looks forwards)
    for h in HORIZONS:
        out[f"target_{h}h"] = y.shift(-h)

    # Drop rows without full PM2.5 history or targets.
    # boundary_layer_height is deliberately NOT used here: tree models accept NaN.
    required = [c for c in out.columns if c.startswith(("pm25_lag", "pm25_roll", "target_"))]
    return out.dropna(subset=required)


def main():
    df = pd.read_parquet(INPUT)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    parts = [build_city(city, g) for city, g in df.groupby("city")]
    features = pd.concat(parts).reset_index()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT, index=False)

    print(f"Saved {len(features)} rows and {features.shape[1]} columns to {OUTPUT}")
    print(features.groupby("city")["time"].agg(["count", "min", "max"]))
    print("\nColumns:")
    print(list(features.columns))
    print("\nMissing values (only columns with gaps):")
    missing = features.isna().sum()
    print(missing[missing > 0])


if __name__ == "__main__":
    main()