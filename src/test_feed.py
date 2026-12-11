import os

import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("WAQI_TOKEN")
if not TOKEN:
    raise SystemExit("WAQI_TOKEN not found. Check your .env file.")

# City -> station name -> WAQI feed id (negative uid -N becomes "A" + N)
STATIONS = {
    "lahore": {
        "punjab_university": "A576556",
        "safari_park": "A576550",
        "gt_road": "A576559",
        "multan_road": "A576547",
        "shahdara": "A576544",
        "barki_road": "A576568",
        "dha_phase_6": "A576565",
        "kahna_nau": "A576562",
    },
    "rawalpindi": {
        "dc_office": "A576574",
        "arid_university": "A576613",
        "drug_testing_lab": "A576592",
    },
    "islamabad": {
        "faisal_avenue": "A521242",
        "street_76": "A520123",
    },
    "faisalabad": {
        "gcu": "A576601",
        "ntu": "A576625",
    },
}


def fetch_station(station_id):
    """Fetch the current reading for one station. Returns None on failure."""
    r = requests.get(
        f"https://api.waqi.info/feed/{station_id}/",
        params={"token": TOKEN},
        timeout=30,
    )
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != "ok":
        print("  API error:", payload.get("data"))
        return None
    return payload["data"]


for city, stations in STATIONS.items():
    print(f"\n=== {city} ===")
    for name, station_id in stations.items():
        data = fetch_station(station_id)
        if data is None:
            print(f"{name} ({station_id}): no data")
            continue
        iaqi = data.get("iaqi", {})
        pm25 = iaqi.get("pm25", {}).get("v")
        time_iso = data.get("time", {}).get("iso")
        print(f"{name} ({station_id}) | aqi={data.get('aqi')} | pm25={pm25} | time={time_iso}")
        print("   fields:", sorted(iaqi.keys()))