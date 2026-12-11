"""Download hourly weather (ERA5 archive) and model-based air quality (CAMS)
for each city from Open-Meteo.

Output: data/raw/openmeteo_history.parquet
Note: model_* columns are model estimates, not real sensor measurements.
"""

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

CITIES = {
    "lahore": (31.52, 74.36),
    "rawalpindi": (33.60, 73.04),
    "islamabad": (33.68, 73.05),
    "faisalabad": (31.42, 73.08),
}

START = date(2022, 9, 1)  # model air quality history starts around here
END = date.today() - timedelta(days=7)  # the archive lags a few days behind

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "boundary_layer_height",
]
AQ_VARS = ["pm2_5", "pm10", "us_aqi"]

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "openmeteo_history.parquet"


def fetch_chunk(url, lat, lon, variables, start, end, retries=3):
    """Download one date range as a DataFrame, retrying on temporary errors."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(variables),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
    }
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 429:
                wait = 30 * attempt
                print(f"    rate limited, waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return pd.DataFrame(r.json()["hourly"])
        except (requests.RequestException, KeyError, ValueError) as exc:
            print(f"    attempt {attempt} failed: {exc}")
            time.sleep(5 * attempt)
    raise SystemExit(f"Giving up on {url} for {start} to {end}")


def year_chunks(start, end):
    """Split a date range into calendar-year chunks."""
    current = start
    while current <= end:
        chunk_end = min(date(current.year, 12, 31), end)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def fetch_city(city, lat, lon):
    """Download and combine weather and model air quality for one city."""
    frames = []
    for chunk_start, chunk_end in year_chunks(START, END):
        print(f"  {city}: {chunk_start} to {chunk_end}")
        weather = fetch_chunk(WEATHER_URL, lat, lon, WEATHER_VARS, chunk_start, chunk_end)
        air = fetch_chunk(AQ_URL, lat, lon, AQ_VARS, chunk_start, chunk_end)
        air = air.rename(columns={c: f"model_{c}" for c in air.columns if c != "time"})
        frames.append(weather.merge(air, on="time", how="left"))
        time.sleep(1)  # be polite to the free API
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "city", city)
    return df


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for city, (lat, lon) in CITIES.items():
        print(f"Downloading {city}...")
        parts.append(fetch_city(city, lat, lon))

    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.to_parquet(OUTPUT, index=False)

    print(f"\nSaved {len(df)} rows to {OUTPUT}")
    print(df.groupby("city")["time"].agg(["count", "min", "max"]))
    print("\nMissing values per column:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()