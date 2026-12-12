"""Produce a live PM2.5 forecast for each city and append it to a log.

For every city the script downloads the last days and the next days of weather and
model-based air quality from Open-Meteo, rebuilds exactly the same features as in
training (build_features.build_city, so there is no training/serving skew) and
predicts 6, 24 and 48 hours ahead with the production models.

All PM2.5 values are in ug/m3 on the CAMS (model) scale, because the proxy models
were trained on CAMS data, not on sensor readings.

Outputs:
    data/forecasts/forecast_log.csv      append-only history of every forecast
    data/forecasts/latest_forecast.csv   only the newest run
"""

import json
import sys
import time
from datetime import datetime, timezone

import lightgbm as lgb
import pandas as pd
import requests

from build_features import HORIZONS, build_city
from evaluation import ROOT
from fetch_openmeteo_history import CITIES, WEATHER_VARS

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
AQ_VARS = ["pm2_5", "pm10"]
PAST_DAYS = 3  # lag features need 48 hours of history
FORECAST_DAYS = 4  # weather up to 48 hours ahead is needed, with some margin

MODEL_DIR = ROOT / "models" / "production"
OUT_DIR = ROOT / "data" / "forecasts"
LOG_PATH = OUT_DIR / "forecast_log.csv"
LATEST_PATH = OUT_DIR / "latest_forecast.csv"
ISO = "%Y-%m-%dT%H:%M:%SZ"


def fetch_hourly(url, lat, lon, variables, retries=3):
    """Download hourly data (recent past plus forecast) as a DataFrame."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(variables),
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
        "timezone": "UTC",
    }
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            df = pd.DataFrame(r.json()["hourly"])
            df["time"] = pd.to_datetime(df["time"], utc=True)
            return df
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"    attempt {attempt} failed: {exc}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"could not download {url}")


def load_models():
    """Load the production models and their metadata."""
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    boosters = {
        int(h): lgb.Booster(model_file=str(MODEL_DIR / info["model_file"]))
        for h, info in meta["horizons"].items()
    }
    return meta, boosters


def forecast_city(city, lat, lon, t0, meta, boosters, run_at):
    """Return one forecast row per horizon for a city."""
    weather = fetch_hourly(WEATHER_URL, lat, lon, WEATHER_VARS)
    air = fetch_hourly(AQ_URL, lat, lon, AQ_VARS)
    air = air.rename(columns={"pm2_5": "model_pm2_5", "pm10": "model_pm10"})
    data = weather.merge(air, on="time", how="inner")

    # Same feature code as training. Rows have targets only where 48 hours of
    # "future" exist, which is why the forecast window is longer than 48 hours.
    feats = build_city(city, data)
    if t0 not in feats.index:
        raise RuntimeError(
            f"{city}: {t0} not in features (available {feats.index.min()} to {feats.index.max()})"
        )

    row = feats.loc[[t0]].copy()
    row["city"] = pd.Categorical(row["city"], categories=meta["city_categories"])

    results = []
    for h in HORIZONS:
        features = meta["horizons"][str(h)]["features"]
        pred = float(boosters[h].predict(row[features])[0])
        results.append(
            {
                "issued_at_utc": t0.strftime(ISO),
                "run_at_utc": run_at,
                "city": city,
                "horizon_h": h,
                "target_time_utc": (t0 + pd.Timedelta(hours=h)).strftime(ISO),
                "lgbm_pm25": round(pred, 1),
                "cams_pm25": round(float(row[f"target_{h}h"].iloc[0]), 1),
                "persistence_pm25": round(float(row["pm25_now"].iloc[0]), 1),
                "roll24_pm25": round(float(row["pm25_roll_mean_24h"].iloc[0]), 1),
            }
        )
    return results


def append_log(rows):
    """Write the latest run and append it to the full log (no duplicates)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    new.to_csv(LATEST_PATH, index=False)
    if LOG_PATH.exists():
        combined = pd.concat([pd.read_csv(LOG_PATH), new], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["issued_at_utc", "city", "horizon_h"], keep="last"
        )
    else:
        combined = new
    combined.to_csv(LOG_PATH, index=False)
    return len(combined)


def main():
    meta, boosters = load_models()
    t0 = pd.Timestamp.now(tz="UTC").floor("h")
    run_at = datetime.now(timezone.utc).strftime(ISO)
    print(f"forecast origin: {t0} (models trained {meta['trained_at_utc']})")

    rows, failures = [], []
    for city, (lat, lon) in CITIES.items():
        print(f"{city}...")
        try:
            rows.extend(forecast_city(city, lat, lon, t0, meta, boosters, run_at))
        except (RuntimeError, AssertionError, KeyError, ValueError) as exc:
            # keep going so one failing city does not block the others
            print(f"  FAILED: {exc}")
            failures.append(city)

    if not rows:
        sys.exit("No forecasts were produced.")

    total = append_log(rows)
    latest = pd.DataFrame(rows)
    print("\nLatest forecasts (ug/m3, CAMS scale):")
    print(
        latest[
            ["city", "horizon_h", "target_time_utc", "lgbm_pm25", "cams_pm25", "persistence_pm25"]
        ].to_string(index=False)
    )
    print(f"\nLog now has {total} rows. Failed cities: {failures or 'none'}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()