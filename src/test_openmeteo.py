"""Check what Open-Meteo returns for Lahore: weather, air quality and history depth."""

from datetime import date, timedelta

import requests

LAT, LON = 31.52, 74.36  # Lahore
TIMEZONE = "UTC"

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
]


def get_hourly(url, hourly, start, end):
    """Request hourly data and return the 'hourly' dict, or None on failure."""
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(hourly),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": TIMEZONE,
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
    return data["hourly"]


def count_values(hourly, name):
    """Count non-null values for one variable."""
    values = hourly.get(name, [])
    return sum(v is not None for v in values), len(values)


# The archive API has a delay of a few days, so stay a week behind today.
end = date.today() - timedelta(days=7)
start = end - timedelta(days=6)

print("1) Weather archive", start, "to", end)
weather = get_hourly(WEATHER_URL, WEATHER_VARS, start, end)
if weather:
    for name in WEATHER_VARS:
        ok, total = count_values(weather, name)
        print(f"   {name}: {ok}/{total} values, first = {weather[name][0]}")

print("\n2) Boundary layer height in the archive (optional variable)")
blh = get_hourly(WEATHER_URL, ["boundary_layer_height"], start, end)
if blh:
    ok, total = count_values(blh, "boundary_layer_height")
    print(f"   boundary_layer_height: {ok}/{total} values")

print("\n3) Air quality (model-based) for the same week")
aq = get_hourly(AQ_URL, ["pm2_5", "pm10", "us_aqi"], start, end)
if aq:
    for name in ["pm2_5", "pm10", "us_aqi"]:
        ok, total = count_values(aq, name)
        print(f"   {name}: {ok}/{total} values, first = {aq[name][0]}")

print("\n4) How far back does model PM2.5 go?")
for year, month in [(2025, 1), (2024, 1), (2023, 1), (2022, 9), (2022, 1), (2021, 1)]:
    s = date(year, month, 1)
    hourly = get_hourly(AQ_URL, ["pm2_5"], s, s + timedelta(days=2))
    if hourly:
        ok, total = count_values(hourly, "pm2_5")
        print(f"   {s}: {ok}/{total} values")
    else:
        print(f"   {s}: not available")