import os
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("WAQI_TOKEN")
if not TOKEN:
    raise SystemExit("WAQI_TOKEN not found. Check your .env file.")

# Bounding box around Punjab: lat1,lng1,lat2,lng2 (south-west to north-east)
BOUNDS = "29.5,70.5,34.0,75.5"

r = requests.get(
    "https://api.waqi.info/v2/map/bounds",
    params={"token": TOKEN, "latlng": BOUNDS, "networks": "all"},
    timeout=30,
)
r.raise_for_status()
payload = r.json()

if payload.get("status") != "ok":
    raise SystemExit(f"API error: {payload.get('data')}")

stations = payload["data"]
print(f"Total stations found: {len(stations)}\n")

rows = []
for s in stations:
    st = s.get("station", {})
    rows.append(
        {
            "uid": s.get("uid"),
            "name": st.get("name", ""),
            "lat": s.get("lat"),
            "lon": s.get("lon"),
            "aqi": s.get("aqi"),
            "time": st.get("time", ""),
        }
    )

# Newest updates first, so active stations appear at the top
rows.sort(key=lambda x: x["time"], reverse=True)

print(f"Today: {datetime.now():%Y-%m-%d %H:%M}\n")
for row in rows:
    print(
        row["uid"], "|", row["name"][:60], "|",
        f'{row["lat"]:.2f},{row["lon"]:.2f}', "| AQI:", row["aqi"], "|", row["time"],
    )