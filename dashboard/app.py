"""Punjab Smog Forecaster: a dashboard that explains air quality in plain language.

Reads the forecast files that the GitHub Actions bot commits to the repository.
Values are on the CAMS model scale (proxy), not calibrated sensor readings.
"""

import altair as alt
import pandas as pd
import streamlit as st

BASE = "https://raw.githubusercontent.com/iamkausarhayat/punjab-smog-forecaster/main/data/forecasts"
LATEST_URL = f"{BASE}/latest_forecast.csv"

# (upper limit in ug/m3, name, colour, advice). Based on the US EPA PM2.5 categories
# (2024 revision). Verify against the EPA website before publishing.
LEVELS = [
    (9.0, "Good", "#2e9e5b", "Air is clean. Enjoy outdoor activities."),
    (35.4, "Moderate", "#c9a000", "Acceptable. Very sensitive people may feel mild effects."),
    (55.4, "Unhealthy for sensitive groups", "#e07b00",
     "Children, elderly and people with asthma or heart problems should limit time outside."),
    (125.4, "Unhealthy", "#d63b3b",
     "Everyone should reduce long outdoor activity. A mask (N95) helps outside."),
    (225.4, "Very unhealthy", "#8f3f97",
     "Avoid outdoor activity. Keep windows closed. Wear an N95 mask if you must go out."),
    (float("inf"), "Hazardous", "#7e0023",
     "Stay indoors. Avoid any outdoor exercise. Wear an N95 mask if you must go out."),
]

st.set_page_config(page_title="Punjab Smog Forecaster", layout="wide")


@st.cache_data(ttl=600)
def load_latest():
    """Download the latest forecast file (cached for 10 minutes)."""
    df = pd.read_csv(LATEST_URL)
    df["issued_at_utc"] = pd.to_datetime(df["issued_at_utc"], utc=True)
    df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True)
    return df


def level_for(value):
    """Return (name, colour, advice) for a PM2.5 value."""
    for upper, name, colour, advice in LEVELS:
        if value <= upper:
            return name, colour, advice
    return LEVELS[-1][1:]


def badge(name, colour):
    """Small coloured label."""
    return (
        f"<span style='background:{colour};color:white;padding:3px 10px;"
        f"border-radius:12px;font-size:0.85rem;font-weight:600'>{name}</span>"
    )


st.title("Punjab Smog Forecaster")
st.caption("What will the air be like in the next 2 days in Punjab's cities?")

with st.container(border=True):
    st.markdown(
        "**What is PM2.5?** Tiny particles of dust, smoke and exhaust, about 30 times thinner "
        "than a human hair. They are small enough to go deep into your lungs and can cause "
        "coughing, eye irritation, asthma attacks and heart problems. In winter, smoke from "
        "traffic, factories and crop burning gets trapped close to the ground. This is what "
        "we call **smog**.\n\n"
        "**The number you see is the amount of these particles in one cubic metre of air "
        "(ug/m3).** Lower is better. The World Health Organization recommends staying under "
        "**15 ug/m3** on an average day."
    )

try:
    data = load_latest()
except Exception as exc:  # network problem or file not published yet
    st.error(f"Could not load the forecast file: {exc}")
    st.stop()

issued = data["issued_at_utc"].iloc[0]
local = issued.tz_convert("Asia/Karachi")
st.write(f"Forecast made on **{local:%d %b %Y, %I:%M %p}** (Pakistan time). It updates every hour.")

city = st.selectbox("Choose your city", sorted(data["city"].unique()), format_func=str.title)
city_df = data[data["city"] == city].sort_values("horizon_h")
now_value = float(city_df["persistence_pm25"].iloc[0])

# Current level
now_name, now_colour, now_advice = level_for(now_value)
with st.container(border=True):
    st.markdown(f"### Model estimate for now in {city.title()}")
    st.markdown(
        f"## {now_value:.0f} ug/m3 &nbsp; {badge(now_name, now_colour)}",
        unsafe_allow_html=True,
    )
    st.write(now_advice)
    st.caption(
        "This is an estimate from a weather-and-atmosphere model, not a reading from a "
        "sensor. Sensors in your city can show a different value."
    )

# One card per forecast horizon
st.markdown("### What is coming")
cols = st.columns(len(city_df))
for col, (_, row) in zip(cols, city_df.iterrows()):
    value = float(row["lgbm_pm25"])
    name, colour, advice = level_for(value)
    when = row["target_time_utc"].tz_convert("Asia/Karachi")
    change = value - now_value
    if abs(change) < 5:
        trend = "About the same as now"
    elif change < 0:
        trend = f"Better than now ({abs(change):.0f} lower)"
    else:
        trend = f"Worse than now ({change:.0f} higher)"
    with col.container(border=True):
        st.markdown(f"**In {int(row['horizon_h'])} hours**")
        st.caption(f"{when:%A, %I %p}")
        st.markdown(f"## {value:.0f} ug/m3")
        st.markdown(badge(name, colour), unsafe_allow_html=True)
        st.write(trend)
        st.caption(advice)

# Chart: "now" followed by the three forecast points
st.markdown("### The next 48 hours")
plot = pd.concat(
    [
        pd.DataFrame(
            {"time": [issued], "Our model": [now_value], "CAMS (weather-model forecast)": [now_value]}
        ),
        city_df.rename(
            columns={
                "target_time_utc": "time",
                "lgbm_pm25": "Our model",
                "cams_pm25": "CAMS (weather-model forecast)",
            }
        )[["time", "Our model", "CAMS (weather-model forecast)"]],
    ],
    ignore_index=True,
)
plot["time"] = plot["time"].dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
long = plot.melt("time", var_name="Source", value_name="PM2.5")
chart = (
    alt.Chart(long)
    .mark_line(point=alt.OverlayMarkDef(size=90))
    .encode(
        x=alt.X("time:T", title="Pakistan time"),
        y=alt.Y("PM2.5:Q", title="PM2.5 (ug/m3)", scale=alt.Scale(zero=True)),
        color=alt.Color("Source:N", title=None),
        tooltip=[
            alt.Tooltip("time:T", title="Time", format="%a %I %p"),
            alt.Tooltip("Source:N"),
            alt.Tooltip("PM2.5:Q", format=".0f"),
        ],
    )
    .properties(height=320)
)
st.altair_chart(chart, use_container_width=True)
st.caption(
    "The first dot is the estimate for right now. The other dots are the forecasts for "
    "6, 24 and 48 hours ahead. The lines between the dots only connect them."
)

with st.expander("Level guide: what do the colours mean?"):
    lower = 0.0
    for upper, name, colour, advice in LEVELS:
        label = f"{lower:.0f}+ ug/m3" if upper == float("inf") else f"{lower:.0f} to {upper:.0f} ug/m3"
        st.markdown(f"{badge(name, colour)} &nbsp; **{label}**: {advice}", unsafe_allow_html=True)
        lower = upper

with st.expander("How does this forecast work?"):
    st.markdown(
        "1. **Collect:** every hour a program downloads current air quality and weather "
        "(wind, humidity, temperature, how high the air can rise) from free public sources.\n"
        "2. **Learn:** a machine-learning model (LightGBM) learned from four years of past "
        "data how pollution changes with the weather. For example, still air with low "
        "temperatures makes smog build up, and strong wind clears it.\n"
        "3. **Predict:** every hour the model looks at today's data and the weather forecast "
        "and predicts the PM2.5 for the next 6, 24 and 48 hours.\n"
        "4. **Check:** every forecast is saved. When the time arrives, we compare it with what "
        "really happened, so we can measure our mistakes honestly."
    )

with st.expander("How much can I trust this?"):
    st.markdown(
        "**Please read this honestly.** This is an early version.\n\n"
        "- The numbers come from a computer model of the atmosphere (CAMS), **not** from "
        "air-quality sensors on the ground. Real sensors in your street may show higher or "
        "lower values.\n"
        "- In tests on past data, our model was 25% to 52% closer to the truth than simple "
        "guesses like \"it will stay the same as now\". That test used the same kind of "
        "model data, so it does not prove the same accuracy against real sensors.\n"
        "- The model often **under-estimates the worst smog days**. On a bad day the real "
        "air can be worse than what we show.\n"
        "- Rawalpindi and Islamabad look almost identical because the source data for both "
        "cities comes from the same grid cell.\n"
        "- We are now collecting real sensor readings. Once we have enough, the forecast "
        "will be calibrated against them and this page will say so.\n\n"
        "**Do not use this page for medical decisions.** If you have a lung or heart "
        "condition, follow your doctor's advice."
    )

with st.expander("Show the raw numbers"):
    st.dataframe(
        city_df[
            ["horizon_h", "target_time_utc", "lgbm_pm25", "cams_pm25", "persistence_pm25"]
        ].rename(
            columns={
                "horizon_h": "Hours ahead",
                "target_time_utc": "Target time (UTC)",
                "lgbm_pm25": "Our model",
                "cams_pm25": "CAMS forecast",
                "persistence_pm25": "Now (CAMS)",
            }
        ),
        hide_index=True,
    )

st.caption("Data: Open-Meteo (CAMS atmospheric model) and WAQI sensors. Code: github.com/iamkausarhayat/punjab-smog-forecaster")