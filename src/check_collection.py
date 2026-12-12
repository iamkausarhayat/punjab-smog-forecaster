"""Summarise how complete the collected WAQI data is."""

from pathlib import Path

import pandas as pd

path = Path(__file__).resolve().parent.parent / "data" / "raw" / "waqi_readings.csv"
df = pd.read_csv(path)
df["obs_time"] = pd.to_datetime(df["obs_time"], utc=True)
df["collected_at_utc"] = pd.to_datetime(df["collected_at_utc"], utc=True)

print("rows:", len(df), "| stations:", df["station_id"].nunique())

print("\nCollection runs (UTC) and rows saved per run:")
print(df.groupby("collected_at_utc").size().to_string())

df["obs_hour"] = df["obs_time"].dt.floor("h")
print("\nStations observed per hour:")
print(df.groupby("obs_hour")["station_id"].nunique().to_string())