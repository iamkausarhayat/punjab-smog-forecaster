"""Check what the Open-Meteo forecast and air-quality APIs return right now
(recent past plus the next days) for Lahore."""

import pandas as pd
import requests

LAT, LON = 31.52, 74.36

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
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


def fetch(url, variables):
    """Return an hourly DataFrame (3 past days + 3 forecast days) or None."""
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(variables),
        "past_days": 3,
        "forecast_days": 3,
        "timezone": "UTC",
    }
    try:
        r = requests.get(url, params=params, timeout=60)
        data = r.json()
    except (requests.RequestException, ValueError) as exc:
        print("  request failed:", exc)
        return None
    if r.status_code != 200 or "hourly" not in data:
        print("  problem:", data.get("reason", data))
        return None
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


now = pd.Timestamp.now(tz="UTC").floor("h")
print("now (UTC):", now)

for name, url, variables in [
    ("Weather forecast API", WEATHER_URL, WEATHER_VARS),
    ("Air quality API", AQ_URL, AQ_VARS),
]:
    print(f"\n{name}")
    df = fetch(url, variables)
    if df is None:
        continue
    print("rows:", len(df), "| from", df.index.min(), "to", df.index.max())
    for col in variables:
        valid = df[col].dropna()
        last = valid.index.max() if len(valid) else None
        print(f"  {col}: {len(valid)}/{len(df)} values, last non-null = {last}")
    print("  values around now:")
    for offset in [-48, -24, 0, 6, 24, 48]:
        t = now + pd.Timedelta(hours=offset)
        if t in df.index:
            shown = ", ".join(f"{c}={df.loc[t, c]}" for c in variables[:3])
            print(f"   {offset:+d}h {t:%m-%d %H:%M}: {shown}")