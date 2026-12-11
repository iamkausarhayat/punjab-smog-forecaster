"""Collect the current WAQI reading for every configured station.

Appends new rows to data/raw/waqi_readings.csv. A reading that is already
stored (same station and same observation time) is skipped.
"""

import csv
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from stations import STATIONS

load_dotenv()
TOKEN = os.getenv("WAQI_TOKEN")
if not TOKEN:
    raise SystemExit("WAQI_TOKEN not found. Check your .env file or repository secret.")

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "waqi_readings.csv"
COLUMNS = [
    "collected_at_utc",
    "city",
    "station",
    "station_id",
    "obs_time",
    "aqi",
    "pm25_aqi",
    "pm10_aqi",
]


def fetch_station(station_id):
    """Return the feed data for one station, or None if the request fails."""
    try:
        r = requests.get(
            f"https://api.waqi.info/feed/{station_id}/",
            params={"token": TOKEN},
            timeout=30,
        )
        r.raise_for_status()
        payload = r.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"  request failed for {station_id}: {exc}")
        return None
    if payload.get("status") != "ok":
        print(f"  API error for {station_id}: {payload.get('data')}")
        return None
    return payload["data"]


def load_existing_keys():
    """Return the set of (station_id, obs_time) pairs already saved."""
    if not OUTPUT.exists():
        return set()
    with OUTPUT.open(newline="", encoding="utf-8") as f:
        return {(row["station_id"], row["obs_time"]) for row in csv.DictReader(f)}


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_keys()
    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    new_rows = []
    for city, stations in STATIONS.items():
        for name, station_id in stations.items():
            data = fetch_station(station_id)
            if data is None:
                continue
            iaqi = data.get("iaqi", {})
            obs_time = data.get("time", {}).get("iso", "")
            if (station_id, obs_time) in existing:
                continue
            new_rows.append(
                {
                    "collected_at_utc": collected_at,
                    "city": city,
                    "station": name,
                    "station_id": station_id,
                    "obs_time": obs_time,
                    "aqi": data.get("aqi", ""),
                    "pm25_aqi": iaqi.get("pm25", {}).get("v", ""),
                    "pm10_aqi": iaqi.get("pm10", {}).get("v", ""),
                }
            )

    write_header = not OUTPUT.exists()
    with OUTPUT.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)

    print(f"Saved {len(new_rows)} new rows to {OUTPUT}")


if __name__ == "__main__":
    main()