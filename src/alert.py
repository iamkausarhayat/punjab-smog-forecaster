"""Send the daily smog summary to a Telegram channel.

Reads data/forecasts/latest_forecast.csv (written by forecast.py) and posts one
message. Values are on the CAMS model scale (proxy), so the message says
"model estimate".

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

ROOT = Path(__file__).resolve().parent.parent
LATEST_PATH = ROOT / "data" / "forecasts" / "latest_forecast.csv"
DASHBOARD_URL = "https://punjab-smog-forecaster-4yp58kr7vz63lm7xmwdvzz.streamlit.app"
MAX_AGE_HOURS = 6  # refuse to send a forecast that is older than this

# (upper limit in ug/m3, name, marker). US EPA PM2.5 categories (2024 revision);
# keep in sync with dashboard/app.py and verify against the EPA website.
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


def build_message():
    """Build the text of the daily message, or exit if the data is stale."""
    df = pd.read_csv(LATEST_PATH)
    df["issued_at_utc"] = pd.to_datetime(df["issued_at_utc"], utc=True)
    issued = df["issued_at_utc"].iloc[0]

    age = pd.Timestamp.now(tz="UTC") - issued
    if age > pd.Timedelta(hours=MAX_AGE_HOURS):
        sys.exit(f"Forecast is {age} old (limit {MAX_AGE_HOURS}h). Not sending.")

    local = issued.tz_convert("Asia/Karachi")
    lines = [
        "Punjab smog forecast (PM2.5 in ug/m3)",
        f"Model estimate issued {local:%d %b, %I:%M %p} Pakistan time",
        "",
    ]
    for city, g in df.groupby("city"):
        g = g.sort_values("horizon_h")
        now = g["persistence_pm25"].iloc[0]
        values = dict(zip(g["horizon_h"], g["lgbm_pm25"]))
        name, marker = level_for(max(values.values()))
        lines.append(
            f"{marker} {city.title()}: now {now:.0f} | 6h {values[6]:.0f} | "
            f"24h {values[24]:.0f} | 48h {values[48]:.0f} ({name})"
        )
    lines += [
        "",
        "These are computer-model estimates, not sensor readings. "
        "Not for medical decisions.",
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
        sys.exit(f"Telegram error {r.status_code}: {r.json().get('description')}")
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