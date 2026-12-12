"""Send the daily smog summary to a Telegram channel.

Reads data/forecasts/latest_forecast.csv (written by forecast.py) and posts one
message. Values are on the CAMS model scale (proxy), so the message says
"model estimate". The label at the end of each line is the worst level reached
by "now" or any of the forecasts, not the level of one particular hour.

Environment variables (from .env locally, from GitHub secrets in Actions):
    TELEGRAM_BOT_TOKEN   token from @BotFather
    TELEGRAM_CHAT_ID     channel username such as @PunjabSmogForecast

Usage:
    python src/alert.py --dry-run    print the message, send nothing
    python src/alert.py              send it
"""

import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from fetch_openmeteo_history import CITIES

ROOT = Path(__file__).resolve().parent.parent
LATEST_PATH = ROOT / "data" / "forecasts" / "latest_forecast.csv"
DASHBOARD_URL = "https://punjab-smog-forecaster-4yp58kr7vz63lm7xmwdvzz.streamlit.app"
MAX_AGE_HOURS = 6  # refuse to send a forecast that is older than this
HORIZONS = [6, 24, 48]

# (upper limit in ug/m3, name, marker). US EPA PM2.5 categories (2024 revision,
# effective May 2024), checked against the EPA AQI fact sheet. Keep in sync with
# dashboard/app.py.
LEVELS = [
    (9.0, "Good", "🟢"),
    (35.4, "Moderate", "🟡"),
    (55.4, "Unhealthy for sensitive groups", "🟠"),
    (125.4, "Unhealthy", "🔴"),
    (225.4, "Very unhealthy", "🟣"),
    (float("inf"), "Hazardous", "🟤"),
]


def level_for(value):
    """Return (name, marker) for a PM2.5 value."""
    for upper, name, marker in LEVELS:
        if value <= upper:
            return name, marker
    return LEVELS[-1][1:]


def clock(ts):
    """Format a UTC timestamp as e.g. 'Sat 7 PM' in Pakistan time."""
    local = ts.tz_convert("Asia/Karachi")
    hour = local.hour % 12 or 12
    suffix = "AM" if local.hour < 12 else "PM"
    return f"{local:%a} {hour} {suffix}"


def build_message():
    """Build the text of the daily message, or exit if the data is stale or empty."""
    df = pd.read_csv(LATEST_PATH)
    df["issued_at_utc"] = pd.to_datetime(df["issued_at_utc"], utc=True)
    issued = df["issued_at_utc"].max()

    age = pd.Timestamp.now(tz="UTC") - issued
    if age > pd.Timedelta(hours=MAX_AGE_HOURS):
        sys.exit(f"Forecast is {age} old (limit {MAX_AGE_HOURS}h). Not sending.")
    df = df[df["issued_at_utc"] == issued]  # use one run only

    local = issued.tz_convert("Asia/Karachi")
    hours_line = "Hours: " + " | ".join(
        f"+{h}h = {clock(issued + pd.Timedelta(hours=h))}" for h in HORIZONS
    )
    lines = [
        "Punjab smog forecast (PM2.5 in ug/m3)",
        f"Model estimate issued {local:%d %b, %I:%M %p} Pakistan time",
        hours_line,
        "",
    ]

    missing = []
    for city in CITIES:
        g = df[df["city"] == city]
        values = dict(zip(g["horizon_h"], g["lgbm_pm25"]))
        if g.empty or any(h not in values for h in HORIZONS):
            missing.append(city.title())
            continue
        now = max(0.0, float(g["persistence_pm25"].iloc[0]))
        ahead = {h: max(0.0, float(values[h])) for h in HORIZONS}
        peak_name, marker = level_for(max([now, *ahead.values()]))
        lines.append(
            f"{marker} {city.title()}: now {now:.0f} | 6h {ahead[6]:.0f} | "
            f"24h {ahead[24]:.0f} | 48h {ahead[48]:.0f} (peak: {peak_name})"
        )

    if len(missing) == len(CITIES):
        sys.exit("No complete forecast for any city. Not sending.")
    if missing:
        lines.append(f"No forecast available for: {', '.join(missing)}")

    lines += [
        "",
        "Computer-model estimates, not sensor readings. Not for medical decisions.",
        "Colours use the EPA 24-hour scale on single-hour values, and the model "
        "tends to under-estimate the worst smog hours.",
        f"Details and explanation: {DASHBOARD_URL}",
    ]
    return "\n".join(lines)


def send(text):
    """Post the message to the Telegram channel."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        sys.exit("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not found.")
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=30,
        )
    except requests.RequestException as exc:
        # Do not print the exception: its text can contain the URL with the token.
        sys.exit(f"Telegram request failed ({type(exc).__name__}).")
    if not r.ok:
        try:
            detail = r.json().get("description")
        except ValueError:
            detail = r.text[:200]
        sys.exit(f"Telegram error {r.status_code}: {detail}")
    print("Message sent.")


def main():
    load_dotenv()
    text = build_message()
    print(text)
    if "--dry-run" in sys.argv:
        print("\n(dry run, nothing sent)")
        return
    send(text)


if __name__ == "__main__":
    main()