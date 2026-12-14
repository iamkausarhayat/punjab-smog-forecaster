"""Evaluate the live forecast log against what really happened (v2).

What is new compared with the first version:
  * every score is also shown PER CITY (a pooled score hides weak cities);
  * the sensor correlation is computed WITHIN each city, so it no longer rewards a
    forecast just for knowing that Lahore is dirtier than Islamabad;
  * a "trend skill" check: did the forecast get the DIRECTION of change right
    (better / worse than now) when compared with real sensors? This does not need
    an AQI <-> ug/m3 conversion;
  * bias on bad-air hours (the dangerous mistake is forecasting too low);
  * win rate against persistence, and pair counts everywhere;
  * the realized-CAMS download now covers the whole log, not just 7 days.

Honest limits (also printed at the end):
  * "realized CAMS" is the truth for the CAMS-scale comparison, so CAMS's own forecast
    is graded against its own later value. Use it only for ours vs persistence.
  * Sensors report AQI, forecasts are ug/m3 (CAMS scale), so against sensors we only
    use rank correlation and direction of change, never MAE.
  * Hourly forecasts overlap in time, so pairs are not fully independent. Treat
    small differences as ties.

Run after git pull --rebase:  python src/evaluate_log.py
Tables are also saved as CSV files in reports/.
"""

import numpy as np
import pandas as pd
import requests

from evaluation import ROOT
from fetch_openmeteo_history import CITIES

LOG_PATH = ROOT / "data" / "forecasts" / "forecast_log.csv"
WAQI_PATH = ROOT / "data" / "raw" / "waqi_readings.csv"
OUT_DIR = ROOT / "reports"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

FORECAST_COLS = ["lgbm_pm25", "cams_pm25", "persistence_pm25", "roll24_pm25"]
SHORT = {
    "lgbm_pm25": "ours",
    "cams_pm25": "cams",
    "persistence_pm25": "persist",
    "roll24_pm25": "roll24",
}
MIN_PAIRS = 30  # a cell with fewer pairs is shown as "-"
SOLID_PAIRS = 100  # fewer pairs than this = early look only
HIGH_CAMS = 100.0  # ug/m3 on the CAMS scale counts as bad air
MOVE_PCT = 0.10  # a sensor change of 10% or more counts as a real move
SENSOR_TOLERANCE = pd.Timedelta(hours=2)  # how stale the "sensor now" may be


# ------------------------------------------------------------------ loading
def load_log(now):
    """Forecast log rows whose target time has already passed."""
    log = pd.read_csv(LOG_PATH)
    log["issued"] = pd.to_datetime(log["issued_at_utc"], utc=True)
    log["target_time"] = pd.to_datetime(log["target_time_utc"], utc=True)
    return log[log["target_time"] <= now].copy()


def realized_cams(days_back):
    """Download past CAMS PM2.5 for every forecast city (covers the whole log)."""
    frames = []
    for city, (lat, lon) in CITIES.items():
        r = requests.get(
            AQ_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "pm2_5",
                "past_days": days_back,
                "forecast_days": 1,
                "timezone": "UTC",
            },
            timeout=60,
        )
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df["city"] = city
        frames.append(df.rename(columns={"time": "target_time", "pm2_5": "cams_actual"}))
    return pd.concat(frames, ignore_index=True)


def sensor_hourly():
    """City average sensor AQI per hour (station average per hour first)."""
    df = pd.read_csv(WAQI_PATH)
    df["hour"] = pd.to_datetime(df["obs_time"], utc=True, errors="coerce").dt.floor("h")
    df["pm25_aqi"] = pd.to_numeric(df["pm25_aqi"], errors="coerce")
    df = df.dropna(subset=["hour", "pm25_aqi"])
    per_station = df.groupby(["city", "station_id", "hour"])["pm25_aqi"].mean().reset_index()
    out = per_station.groupby(["city", "hour"])["pm25_aqi"].mean().reset_index()
    return out.rename(columns={"hour": "target_time", "pm25_aqi": "sensor_aqi"})


# ------------------------------------------------------------------ helpers
def spearman(a, b):
    """Rank correlation, or NaN when there are too few pairs or no variation."""
    if len(a) < MIN_PAIRS or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return a.corr(b, method="spearman")


def show(title, table):
    print(f"\n{title}")
    print(table.round(2).to_string(index=False, na_rep="-"))


def verdict(diff, n):
    """Plain-words label for the gap between our model and CAMS."""
    if pd.isna(diff):
        return "-"
    if n < SOLID_PAIRS:
        return "too few pairs"
    if diff > 0.10:
        return "ours ahead"
    if diff < -0.10:
        return "CAMS ahead"
    return "tie"


# ------------------------------------------------------------------ analyses
def mae_table(df, by):
    """MAE against realized CAMS, skill and win rate versus persistence."""
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n"] = len(g)
        for col in FORECAST_COLS:
            row[SHORT[col]] = (g[col] - g["cams_actual"]).abs().mean()
        row["skill_vs_persist_%"] = 100 * (1 - row["ours"] / row["persist"]) if row["persist"] > 0 else np.nan
        ours_err = (g["lgbm_pm25"] - g["cams_actual"]).abs()
        pers_err = (g["persistence_pm25"] - g["cams_actual"]).abs()
        row["win_rate_vs_persist_%"] = 100 * (ours_err < pers_err).mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    value_cols = list(SHORT.values()) + ["skill_vs_persist_%", "win_rate_vs_persist_%"]
    table.loc[table["n"] < MIN_PAIRS, value_cols] = np.nan
    return table


def high_bias_table(df):
    """Mean error (forecast minus actual) on bad-air hours; negative = too low."""
    high = df[df["cams_actual"] >= HIGH_CAMS]
    rows = []
    for h, g in high.groupby("horizon_h"):
        row = {"horizon_h": h, "n_bad_air_hours": len(g)}
        for col in ["lgbm_pm25", "cams_pm25", "persistence_pm25"]:
            row[f"bias_{SHORT[col]}"] = (g[col] - g["cams_actual"]).mean() if len(g) >= MIN_PAIRS else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def corr_by_city(both):
    """Within-city rank correlation with real sensors, plus the mean over cities."""
    rows = []
    for (h, city), g in both.groupby(["horizon_h", "city"]):
        row = {"horizon_h": h, "city": city, "n": len(g)}
        for col in FORECAST_COLS:
            row[SHORT[col]] = spearman(g[col], g["sensor_aqi"])
        rows.append(row)
    table = pd.DataFrame(rows)

    means = []
    for h, g in table.groupby("horizon_h"):
        ok = g[g["n"] >= MIN_PAIRS]
        if ok.empty:
            continue
        row = {"horizon_h": h, "city": "MEAN of cities", "n": int(ok["n"].sum())}
        for name in SHORT.values():
            row[name] = ok[name].mean()
        means.append(row)
    table = pd.concat([table, pd.DataFrame(means)], ignore_index=True)
    table["ours-cams"] = table["ours"] - table["cams"]
    table["verdict"] = [
        verdict(d, n) if c == "MEAN of cities" else ""
        for d, n, c in zip(table["ours-cams"], table["n"], table["city"])
    ]
    return table.sort_values(["horizon_h", "city"]).reset_index(drop=True)


def trend_table(log, sensors):
    """Did the forecast get the direction of change right, judged by real sensors?"""
    left = log.sort_values("issued")
    right = sensors.rename(columns={"target_time": "sensor_time", "sensor_aqi": "sensor_now"})
    right = right.sort_values("sensor_time")
    df = pd.merge_asof(
        left, right, left_on="issued", right_on="sensor_time", by="city",
        direction="backward", tolerance=SENSOR_TOLERANCE,
    )
    df = df.merge(sensors, on=["city", "target_time"], how="inner")  # adds sensor_aqi at target
    df = df.dropna(subset=["sensor_now", "sensor_aqi"])

    df["actual_change"] = df["sensor_aqi"] - df["sensor_now"]
    df["ours_change"] = df["lgbm_pm25"] - df["persistence_pm25"]
    df["cams_change"] = df["cams_pm25"] - df["persistence_pm25"]

    rows = []
    for h, g in df.groupby("horizon_h"):
        moves = g[g["actual_change"].abs() >= MOVE_PCT * g["sensor_now"]]
        row = {
            "horizon_h": h,
            "n": len(g),
            "ours_corr": spearman(g["ours_change"], g["actual_change"]),
            "cams_corr": spearman(g["cams_change"], g["actual_change"]),
            "real_moves": len(moves),
        }
        if len(moves) >= MIN_PAIRS:
            actual_sign = np.sign(moves["actual_change"])
            row["ours_direction_right_%"] = 100 * (np.sign(moves["ours_change"]) == actual_sign).mean()
            row["cams_direction_right_%"] = 100 * (np.sign(moves["cams_change"]) == actual_sign).mean()
        else:
            row["ours_direction_right_%"] = np.nan
            row["cams_direction_right_%"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    now = pd.Timestamp.now(tz="UTC").floor("h")
    log = load_log(now)
    print(f"forecasts whose target time has passed: {len(log)}")
    if log.empty:
        print("Nothing to evaluate yet. Try again tomorrow.")
        return
    print(f"forecast period: {log['issued'].min():%d %b %H:%M} to {log['issued'].max():%d %b %H:%M} UTC")
    print("pairs per horizon:", log.groupby("horizon_h").size().to_dict())

    OUT_DIR.mkdir(exist_ok=True)

    # 1) Against realized CAMS (same scale as the model)
    days_back = int(min(92, max(2, (now - log["target_time"].min()).days + 2)))
    merged = log.merge(realized_cams(days_back), on=["city", "target_time"], how="inner")

    by_h = mae_table(merged, ["horizon_h"])
    show("1) MAE against realized CAMS, all cities (ug/m3, lower is better)", by_h)
    by_h.to_csv(OUT_DIR / "live_eval_mae.csv", index=False)

    by_city = mae_table(merged, ["horizon_h", "city"])
    show("2) The same, per city", by_city)
    by_city.to_csv(OUT_DIR / "live_eval_mae_by_city.csv", index=False)

    high = high_bias_table(merged)
    show(f"3) Bias on bad-air hours (CAMS >= {HIGH_CAMS:.0f}); negative = forecast too low", high)
    high.to_csv(OUT_DIR / "live_eval_high_bias.csv", index=False)

    # 4) Against real sensors (rank correlation, no unit conversion)
    sensors = sensor_hourly()
    both = log.merge(sensors, on=["city", "target_time"], how="inner")
    print(f"\nforecast/sensor pairs: {len(both)}")
    if len(both) >= MIN_PAIRS:
        corr = corr_by_city(both)
        show("4) Rank correlation with real sensors, WITHIN each city (higher is better)", corr)
        corr.to_csv(OUT_DIR / "live_eval_sensor_corr.csv", index=False)
    else:
        print(f"Need at least {MIN_PAIRS} forecast/sensor pairs. Wait for more data.")

    # 5) Direction of change against real sensors
    trend = trend_table(log, sensors)
    if not trend.empty:
        show("5) Direction of change vs real sensors (correlation of the predicted and the real change)", trend)
        trend.to_csv(OUT_DIR / "live_eval_trend.csv", index=False)

    print(
        "\nHow to read this:\n"
        f"  - '-' means fewer than {MIN_PAIRS} pairs. Under {SOLID_PAIRS} pairs is an early look only.\n"
        "  - Table 1-3: 'truth' is realized CAMS, so CAMS's own forecast is graded against itself.\n"
        "    Use these tables to compare ours against persistence, not against CAMS.\n"
        "  - Table 4-5 use real sensors. A gap smaller than 0.10 is a tie.\n"
        "  - Do not change the model while you are collecting evidence."
    )


if __name__ == "__main__":
    main()