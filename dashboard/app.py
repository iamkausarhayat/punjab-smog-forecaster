"""Punjab Smog Forecaster: an easy-to-read air quality dashboard.

Main view: real sensor readings (AQI) collected every 30 minutes from the WAQI network.
Extras: 24-hour history chart, area-by-area list, experimental forecast trend.

Photos: put level1.jpg ... level6.jpg in dashboard/images/ (level1 = clear sky,
level6 = thickest smog). If a photo is missing, a drawn skyline is shown instead.
"""

import base64
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE = "https://raw.githubusercontent.com/iamkausarhayat/punjab-smog-forecaster/main/data"
LATEST_URL = f"{BASE}/forecasts/latest_forecast.csv"
SENSOR_URL = f"{BASE}/raw/waqi_readings.csv"
MAX_SENSOR_AGE_H = 6  # ignore sensor readings older than this
STALE_AFTER_H = 3  # mark a reading as delayed after this many hours
CITY_ORDER = ["Lahore", "Rawalpindi", "Islamabad", "Faisalabad"]
IMG_DIR = Path(__file__).resolve().parent / "images"

# Standard AQI categories (0-500 scale). "sky_*" and "haze" drive the fallback drawing.
LEVELS = [
    dict(upper=50, name="Good", simple="Clean air", urdu="Hawa saaf hai",
         colour="#2e9e5b", fg="#ffffff", sky_top="#3f9ddf", sky_bottom="#c4e8ff", haze=0.0,
         advice="Air is clean. Enjoy your day outside.",
         outdoor="Fine for everyone", mask="Not needed", windows="Keep open"),
    dict(upper=100, name="Moderate", simple="Acceptable air", urdu="Hawa theek hai",
         colour="#e0b400", fg="#222222", sky_top="#68acd6", sky_bottom="#dcecf3", haze=0.12,
         advice="Fine for most people. Very sensitive people may feel mild discomfort.",
         outdoor="Fine for most", mask="Not needed", windows="Open is OK"),
    dict(upper=150, name="Unhealthy for sensitive groups", simple="Bad for sensitive people",
         urdu="Bacho, boorhon aur dama walon ke liye kharab",
         colour="#e07b00", fg="#ffffff", sky_top="#8fb0c4", sky_bottom="#e6d9b8", haze=0.3,
         advice="Children, elderly people and people with asthma or heart problems should limit time outside.",
         outdoor="Limit if sensitive", mask="Sensitive people: yes", windows="Open briefly"),
    dict(upper=200, name="Unhealthy", simple="Bad air", urdu="Hawa kharab hai",
         colour="#d63b3b", fg="#ffffff", sky_top="#b59a78", sky_bottom="#d8bf94", haze=0.5,
         advice="Everyone should reduce long time outdoors. An N95 mask helps outside.",
         outdoor="Keep it short", mask="N95 advised", windows="Keep closed"),
    dict(upper=300, name="Very unhealthy", simple="Very bad air", urdu="Hawa bohat kharab hai",
         colour="#8f3f97", fg="#ffffff", sky_top="#8a6a5a", sky_bottom="#b9987a", haze=0.7,
         advice="Avoid outdoor activity and keep windows closed. Wear an N95 mask if you must go out.",
         outdoor="Avoid", mask="N95 needed", windows="Closed"),
    dict(upper=float("inf"), name="Hazardous", simple="Dangerous air", urdu="Hawa khatarnak hai",
         colour="#7e0023", fg="#ffffff", sky_top="#5a4038", sky_bottom="#8a6a52", haze=0.85,
         advice="Stay indoors and do not exercise outside. Wear an N95 mask if you must go out.",
         outdoor="Stay indoors", mask="N95 a must", windows="Closed"),
]

st.set_page_config(page_title="Punjab Smog Forecaster", layout="wide")


def h(text):
    """Join an HTML block into one line so Markdown does not treat it as code."""
    return "".join(line.strip() for line in text.splitlines())


def level_for(aqi):
    for level in LEVELS:
        if aqi <= level["upper"]:
            return level
    return LEVELS[-1]


@st.cache_data
def photo_uri(path_str):
    """Read a photo and return it as an inline data URI."""
    path = Path(path_str)
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def media_html(level):
    """Real photo for this air level; falls back to the drawn skyline."""
    number = LEVELS.index(level) + 1
    for ext in ("jpg", "jpeg", "png"):
        path = IMG_DIR / f"level{number}.{ext}"
        if path.exists():
            return (f"<img src='{photo_uri(str(path))}' "
                    "style='display:block;width:100%;height:280px;object-fit:cover'>")
    return scene(level)


@st.cache_data(ttl=600)
def load_all_sensors():
    """Every stored sensor reading (needed for the 24-hour history)."""
    df = pd.read_csv(SENSOR_URL)
    df["obs_time"] = pd.to_datetime(df["obs_time"], utc=True, errors="coerce")
    df["pm25_aqi"] = pd.to_numeric(df["pm25_aqi"], errors="coerce")
    df = df.dropna(subset=["obs_time", "pm25_aqi"])
    df["city"] = df["city"].str.title()
    return df


def latest_per_station(df):
    """Newest recent reading of every station."""
    if df.empty:
        return df
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=MAX_SENSOR_AGE_H)
    recent = df[df["obs_time"] >= cutoff]
    return recent.sort_values("obs_time").groupby("station_id", as_index=False).tail(1)


@st.cache_data(ttl=600)
def load_forecast():
    df = pd.read_csv(LATEST_URL)
    df["issued_at_utc"] = pd.to_datetime(df["issued_at_utc"], utc=True)
    df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True)
    return df


def history_series(all_data, city, hours=24):
    """Hourly city average AQI for the last N hours (station average per hour first)."""
    if all_data.empty:
        return pd.Series(dtype=float)
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    d = all_data[(all_data["city"] == city) & (all_data["obs_time"] >= cutoff)].copy()
    if d.empty:
        return pd.Series(dtype=float)
    d["hour"] = d["obs_time"].dt.floor("h")
    per_station = d.groupby(["hour", "station_id"])["pm25_aqi"].mean().reset_index()
    return per_station.groupby("hour")["pm25_aqi"].mean()


def history_chart(series):
    """Line chart of the last 24 hours with coloured AQI bands behind it."""
    data = series.rename("AQI").reset_index()
    data["time"] = data["hour"].dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    ymax = max(250.0, float(data["AQI"].max()) * 1.15)
    scale = alt.Scale(domain=[0, ymax])
    edges = [0, 50, 100, 150, 200, 300, 500]
    bands = pd.DataFrame(
        [{"low": lo, "high": hi, "colour": lv["colour"]}
         for lo, hi, lv in zip(edges[:-1], edges[1:], LEVELS)]
    )
    shade = (
        alt.Chart(bands)
        .mark_rect(opacity=0.14, clip=True)
        .encode(
            y=alt.Y("low:Q", title="AQI", scale=scale),
            y2="high:Q",
            color=alt.Color("colour:N", scale=None, legend=None),
        )
    )
    line = (
        alt.Chart(data)
        .mark_line(color="#f2f2f2", point=alt.OverlayMarkDef(color="#f2f2f2", size=50))
        .encode(
            x=alt.X("time:T", title="Pakistan time"),
            y=alt.Y("AQI:Q", title="AQI", scale=scale),
            tooltip=[alt.Tooltip("time:T", title="Time", format="%a %I %p"),
                     alt.Tooltip("AQI:Q", format=".0f")],
        )
    )
    return (shade + line).properties(height=280)


def scene(level):
    """Draw a city skyline that gets hazier as the air gets worse (fallback only)."""
    haze = level["haze"]
    sun_opacity = max(0.15, 1.0 - haze)
    blur = 1 + 8 * haze
    far = [(40, 50, 70), (110, 40, 95), (170, 60, 60), (250, 45, 85), (320, 55, 65),
           (400, 40, 100), (470, 60, 75), (550, 50, 90), (620, 45, 60), (690, 60, 80), (750, 40, 70)]
    near = [(0, 70, 110), (90, 55, 140), (160, 80, 100), (260, 50, 125), (330, 70, 95),
            (420, 60, 150), (500, 80, 105), (600, 55, 130), (675, 70, 100), (750, 50, 120)]
    far_rects = "".join(f"<rect x='{x}' y='{200 - ht}' width='{w}' height='{ht}'/>" for x, w, ht in far)
    near_rects = "".join(f"<rect x='{x}' y='{200 - ht}' width='{w}' height='{ht}'/>" for x, w, ht in near)
    return h(f"""
<svg viewBox="0 0 800 200" preserveAspectRatio="xMidYMid slice" style="display:block;width:100%;height:200px">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="{level['sky_top']}"/>
<stop offset="1" stop-color="{level['sky_bottom']}"/>
</linearGradient>
<filter id="sunblur"><feGaussianBlur stdDeviation="{blur}"/></filter>
</defs>
<rect width="800" height="200" fill="url(#sky)"/>
<circle cx="620" cy="55" r="26" fill="#fff4c2" opacity="{sun_opacity}" filter="url(#sunblur)"/>
<g fill="#5c6b7a" opacity="0.65">{far_rects}</g>
<rect width="800" height="200" fill="#cbb99a" opacity="{haze * 0.8}"/>
<g fill="#2b3440">{near_rects}
<path d="M 335 105 a 30 30 0 0 1 60 0 z"/>
<rect x="325" y="60" width="8" height="45"/>
<rect x="397" y="60" width="8" height="45"/>
</g>
<rect width="800" height="200" fill="#cbb99a" opacity="{haze * 0.45}"/>
</svg>""")


def badge(text, level):
    return (f"<span style='background:{level['colour']};color:{level['fg']};padding:4px 12px;"
            f"border-radius:14px;font-weight:700;font-size:0.95rem'>{text}</span>")


def hero(city, aqi, sensors, updated, worst_name, worst_aqi, level):
    sensor_text = "Reading from 1 sensor" if sensors == 1 else f"Average of {sensors} sensors"
    worst = ""
    if worst_name and worst_aqi > aqi + 20:
        worst = f"<div style='color:#bbb;margin-top:6px'>Worst area right now: {worst_name} (AQI {worst_aqi:.0f})</div>"
    return h(f"""
<div style="border-radius:18px;overflow:hidden;border:1px solid #333;background:#161616;color:#f2f2f2">
{media_html(level)}
<div style="padding:20px 24px;border-left:8px solid {level['colour']}">
<div style="color:#aaa">Air quality in</div>
<div style="font-size:2rem;font-weight:700">{city}</div>
<div style="display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;margin-top:4px">
<span style="font-size:4.2rem;font-weight:800;color:{level['colour']};line-height:1">{aqi:.0f}</span>
<span style="color:#aaa">AQI</span>
{badge(level['simple'], level)}
</div>
<div style="font-size:1.1rem;margin-top:10px;font-weight:600">{level['urdu']}</div>
<div style="font-size:1.05rem;margin-top:4px">{level['advice']}</div>
{worst}
<div style="color:#888;margin-top:10px;font-size:0.85rem">{sensor_text} (WAQI network). Latest reading {updated}. The photo is a typical example of this air level, not a live camera.</div>
</div>
</div>""")


def tiles(level):
    items = [("🚶", "Going outside", level["outdoor"]), ("😷", "Mask", level["mask"]),
             ("🏠", "Windows", level["windows"])]
    cells = "".join(
        f"<div style='flex:1;min-width:150px;background:#1d1d1d;border:1px solid #333;border-radius:14px;"
        f"padding:14px 16px;color:#f2f2f2'><div style='font-size:1.6rem'>{icon}</div>"
        f"<div style='color:#aaa;font-size:0.85rem'>{title}</div>"
        f"<div style='font-weight:700;font-size:1.05rem'>{text}</div></div>"
        for icon, title, text in items
    )
    return h(f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin:14px 0'>{cells}</div>")


def area_list(city_sensors):
    """Every sensor area in the city, worst first, with a coloured bar."""
    now = pd.Timestamp.now(tz="UTC")
    rows = ""
    for _, r in city_sensors.sort_values("pm25_aqi", ascending=False).iterrows():
        lv = level_for(r["pm25_aqi"])
        age_h = (now - r["obs_time"]).total_seconds() / 3600
        age = f"{age_h * 60:.0f} min ago" if age_h < 1 else f"{age_h:.0f} h ago"
        delayed = " (delayed)" if age_h > STALE_AFTER_H else ""
        width = min(100.0, r["pm25_aqi"] / 3)  # AQI 300 fills the bar
        name = str(r["station"]).replace("_", " ").title()
        rows += (
            "<div style='display:flex;align-items:center;gap:12px;margin:10px 0;color:#f2f2f2'>"
            f"<div style='width:170px;flex-shrink:0'><div style='font-weight:600'>{name}</div>"
            f"<div style='color:#888;font-size:0.8rem'>{age}{delayed}</div></div>"
            "<div style='flex:1;background:#262626;border-radius:8px;height:14px'>"
            f"<div style='width:{width:.0f}%;height:14px;border-radius:8px;background:{lv['colour']}'></div></div>"
            f"<div style='width:56px;text-align:right;font-weight:800;color:{lv['colour']}'>{r['pm25_aqi']:.0f}</div>"
            "</div>"
        )
    return h(
        "<div style='background:#1d1d1d;border:1px solid #333;border-radius:14px;padding:8px 18px'>"
        f"{rows}</div>"
    )


def city_strip(summary, selected):
    cells = ""
    for city, row in summary.sort_values("aqi", ascending=False).iterrows():
        lv = level_for(row["aqi"])
        border = "2px solid #ffffff" if city == selected else "1px solid #333"
        cells += (
            f"<div style='flex:1;min-width:140px;background:#1d1d1d;border:{border};"
            f"border-top:6px solid {lv['colour']};border-radius:12px;padding:10px 14px;color:#f2f2f2'>"
            f"<div style='color:#aaa;font-size:0.85rem'>{city}</div>"
            f"<div style='font-size:1.8rem;font-weight:800;color:{lv['colour']}'>{row['aqi']:.0f}</div>"
            f"<div style='font-size:0.85rem'>{lv['simple']}</div></div>"
        )
    return h(f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin:10px 0'>{cells}</div>")


def trend_for(model, now):
    ratio = model / max(now, 1.0)
    pct = abs(ratio - 1) * 100
    if ratio < 0.85:
        return "⬇️", "Getting better", f"about {pct:.0f}% lower than now", "#2e9e5b"
    if ratio > 1.15:
        return "⬆️", "Getting worse", f"about {pct:.0f}% higher than now", "#d63b3b"
    return "➡️", "About the same", "close to now", "#8a8a8a"


def forecast_cards(city_df):
    now_value = float(city_df["persistence_pm25"].iloc[0])
    cells = ""
    for _, row in city_df.sort_values("horizon_h").iterrows():
        icon, word, detail, colour = trend_for(float(row["lgbm_pm25"]), now_value)
        when = row["target_time_utc"].tz_convert("Asia/Karachi")
        cells += (
            f"<div style='flex:1;min-width:180px;background:#1d1d1d;border:1px solid #333;"
            f"border-top:6px solid {colour};border-radius:14px;padding:14px 16px;color:#f2f2f2'>"
            f"<div style='color:#aaa;font-size:0.85rem'>In {int(row['horizon_h'])} hours ({when:%a %I %p})</div>"
            f"<div style='font-size:2rem'>{icon}</div>"
            f"<div style='font-weight:800;font-size:1.2rem;color:{colour}'>{word}</div>"
            f"<div style='color:#bbb;font-size:0.9rem'>{detail}</div></div>"
        )
    return h(f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin:10px 0'>{cells}</div>")


# ---------------------------------------------------------------- page
st.title("Punjab Smog Forecaster")
st.caption("Is there smog in your city right now, and what will happen next?")

try:
    all_data = load_all_sensors()
except Exception:
    all_data = pd.DataFrame()
sensors = latest_per_station(all_data)
try:
    forecast = load_forecast()
except Exception:
    forecast = pd.DataFrame()

if sensors.empty and forecast.empty:
    st.error("Data could not be loaded right now. Please try again in a few minutes.")
    st.stop()

summary = pd.DataFrame()
worst_rows = pd.DataFrame()
if not sensors.empty:
    summary = sensors.groupby("city").agg(
        aqi=("pm25_aqi", "mean"), sensors=("station_id", "nunique"), updated=("obs_time", "max")
    )
    worst_rows = sensors.loc[sensors.groupby("city")["pm25_aqi"].idxmax()].set_index("city")

all_cities = sorted(
    set(summary.index) | set(forecast["city"].str.title() if not forecast.empty else []),
    key=lambda c: (CITY_ORDER.index(c) if c in CITY_ORDER else 99, c),
)
city = st.radio("City", all_cities, horizontal=True, label_visibility="collapsed")

st.markdown("### Right now")
if city in summary.index:
    row = summary.loc[city]
    level = level_for(row["aqi"])
    worst = worst_rows.loc[city]
    updated = row["updated"].tz_convert("Asia/Karachi").strftime("%d %b, %I:%M %p")
    st.markdown(
        hero(city, row["aqi"], int(row["sensors"]), updated,
             str(worst["station"]).replace("_", " ").title(), float(worst["pm25_aqi"]), level),
        unsafe_allow_html=True,
    )
    st.markdown(tiles(level), unsafe_allow_html=True)
    st.caption("AQI is a score from 0 to 500. Lower is better. Under 50 is clean air, above 150 is bad for everyone.")

    st.markdown("### Last 24 hours")
    hist = history_series(all_data, city)
    if len(hist) >= 3:
        st.altair_chart(history_chart(hist), width="stretch")
        st.caption("City average per hour. The coloured bands match the air-quality levels. "
                   "Gaps appear when sensors did not report.")
    else:
        st.info("Not enough history yet to draw the chart. It fills up as data is collected.")

    st.markdown(f"### Areas in {city}")
    st.markdown(area_list(sensors[sensors["city"] == city]), unsafe_allow_html=True)

    st.markdown("### All cities")
    st.markdown(city_strip(summary, city), unsafe_allow_html=True)
else:
    st.info(f"No fresh sensor reading for {city} in the last {MAX_SENSOR_AGE_H} hours. "
            "Sensors sometimes go offline. Please check again soon.")

st.markdown("### What will happen next? (experimental)")
if not forecast.empty and city.lower() in set(forecast["city"]):
    city_df = forecast[forecast["city"] == city.lower()]
    issued = city_df["issued_at_utc"].iloc[0].tz_convert("Asia/Karachi")
    st.markdown(forecast_cards(city_df), unsafe_allow_html=True)
    st.caption(f"Computer-model forecast made on {issued:%d %b, %I:%M %p} (Pakistan time). "
               "It shows the direction of change, not an exact number.")
elif city not in CITY_ORDER:
    st.info("The experimental forecast covers only Lahore, Rawalpindi, Islamabad and Faisalabad for now.")
else:
    st.info("Forecast is not available right now.")

with st.expander("What is smog and PM2.5?"):
    st.markdown(
        "PM2.5 means tiny particles of dust, smoke and exhaust, about 30 times thinner than a human hair. "
        "They go deep into your lungs and can cause coughing, eye irritation, asthma attacks and heart problems. "
        "In winter, smoke from traffic, factories and crop burning gets trapped close to the ground. "
        "This is what we call smog. AQI turns the PM2.5 reading into one easy score."
    )

with st.expander("How much can I trust this?"):
    st.markdown(
        "- **The numbers** come from real air-quality sensors (WAQI network), collected every 30 minutes. "
        "Sensors can be 1 to 3 hours behind and a few may be offline. They can differ a little from "
        "other websites that use other stations.\n"
        "- **The forecast is experimental.** In our first live checks it was not yet better than the free "
        "weather-model forecast, so treat it as a rough guide to the direction of change.\n"
        "- This page is for information. It is not medical advice. If you have a lung or heart condition, "
        "follow your doctor's advice."
    )

st.caption("Data: WAQI (aqicn.org) sensor network and Open-Meteo (CAMS model). "
           "Code: github.com/iamkausarhayat/punjab-smog-forecaster")