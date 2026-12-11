import os
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("WAQI_TOKEN")
if not TOKEN:
    raise SystemExit("WAQI_TOKEN not found. Check your .env file.")


def search(keyword):
    """Search WAQI stations by keyword and return the list of matches."""
    r = requests.get(
        "https://api.waqi.info/search/",
        params={"token": TOKEN, "keyword": keyword},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "ok":
        print("API error:", data.get("data"))
        return []
    return data["data"]


for city in ["Lahore", "Rawalpindi", "Islamabad", "Faisalabad", "Multan"]:
    print(f"\n=== {city} ===")
    for s in search(city):
        print(s["uid"], "|", s["station"]["name"], "| AQI:", s["aqi"], "|", s["time"]["stime"])