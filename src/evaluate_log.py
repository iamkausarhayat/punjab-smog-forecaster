"""Compare logged forecasts with what actually happened.

1) Against realized CAMS values (same scale as the proxy models): MAE per horizon.
2) Against real sensor readings (WAQI): Spearman rank correlation only, because the
   sensor value is an AQI score and the AQI -> ug/m3 conversion is not decided yet.

Run it after the forecast log has a day or more of history.
"""

import pandas as pd
import requests

from evaluation import ROOT
from fetch_openmeteo_history import CITIES

LOG_PATH = ROOT / "data" / "forecasts" / "forecast_log.csv"
WAQI_PATH = ROOT / "data" / "raw" / "waqi_readings.csv"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_COLS = ["lgbm_pm25", "cams_pm25", "persistence_pm25", "roll24_pm25"]
MIN_PAIRS = 20  # do not report a statistic on fewer pairs than this


def realized_cams():
    """Download the last 7 days of CAMS PM2.5 for every city."""
    frames = []
    for city, (lat, lon) in CITIES.items():
        r = requests.get(
            AQ_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "pm2_5",
                "past_days": 7,
                "forecast_days": 1,
                "timezone": "UTC",
            },
            timeout=60,
        )
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df["city"] = city
        frames.append(df.rename(columns={"time": "target_time", "pm2_5": "cams_actual"}))
    return pd.concat(frames, ignore_index=True)


def sensor_hourly():
    """Mean sensor AQI (pm25_aqi) per city and hour."""
    df = pd.read_csv(WAQI_PATH)
    df["target_time"] = pd.to_datetime(df["obs_time"], utc=True).dt.floor("h")
    df["pm25_aqi"] = pd.to_numeric(df["pm25_aqi"], errors="coerce")
    return (
        df.groupby(["city", "target_time"])["pm25_aqi"]
        .mean()
        .rename("sensor_aqi")
        .reset_index()
    )


def main():
    now = pd.Timestamp.now(tz="UTC").floor("h")
    log = pd.read_csv(LOG_PATH)
    log["target_time"] = pd.to_datetime(log["target_time_utc"], utc=True)
    log = log[log["target_time"] <= now]
    print(f"forecasts whose target time has passed: {len(log)}")
    if log.empty:
        print("Nothing to evaluate yet. Try again tomorrow.")
        return

    # 1) Against realized CAMS
    merged = log.merge(realized_cams(), on=["city", "target_time"], how="inner")
    rows = []
    for h, g in merged.groupby("horizon_h"):
        row = {"horizon_h": h, "n": len(g)}
        for col in FORECAST_COLS:
            row[col] = (g[col] - g["cams_actual"]).abs().mean()
        rows.append(row)
    print("\nMAE against realized CAMS (ug/m3):")
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    # 2) Against real sensors (rank correlation, no unit conversion needed)
    both = log.merge(sensor_hourly(), on=["city", "target_time"], how="inner")
    print(f"\nforecast/sensor pairs: {len(both)}")
    if len(both) < MIN_PAIRS:
        print(f"Need at least {MIN_PAIRS} pairs for a correlation. Wait for more data.")
        return
    rows = []
    for h, g in both.groupby("horizon_h"):
        row = {"horizon_h": h, "n": len(g)}
        for col in FORECAST_COLS:
            row[col] = g[col].corr(g["sensor_aqi"], method="spearman")
        rows.append(row)
    print("\nSpearman correlation with sensor AQI (higher is better):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()