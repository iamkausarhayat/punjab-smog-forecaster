"""Check that the sensor-only cities in stations.py return live data.

Prints one line per station. It does NOT write to any file, so it is safe to run
before git pull or git push.
"""

import os

import requests
from dotenv import load_dotenv

from stations import STATIONS

MAIN_CITIES = {"lahore", "rawalpindi", "islamabad", "faisalabad"}

load_dotenv()
TOKEN = os.getenv("WAQI_TOKEN")
if not TOKEN:
    raise SystemExit("WAQI_TOKEN not found. Check your .env file.")

for city, stations in STATIONS.items():
    if city in MAIN_CITIES:
        continue
    print(f"\n=== {city} ===")
    for name, station_id in stations.items():
        try:
            r = requests.get(
                f"https://api.waqi.info/feed/{station_id}/",
                params={"token": TOKEN},
                timeout=30,
            )
            payload = r.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"{name} ({station_id}): request failed ({type(exc).__name__})")
            continue
        if payload.get("status") != "ok":
            print(f"{name} ({station_id}): API error: {payload.get('data')}")
            continue
        data = payload["data"]
        pm25 = data.get("iaqi", {}).get("pm25", {}).get("v")
        when = data.get("time", {}).get("iso")
        flag = "OK" if pm25 not in (None, "") else "NO PM2.5 VALUE"
        print(f"{name} ({station_id}) | pm25_aqi={pm25} | time={when} | {flag}")