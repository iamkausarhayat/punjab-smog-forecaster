"""Step 10 (v1, early version): calibrate the forecast to real sensors.

Goal: predict the real sensor AQI of a city at 6, 24 and 48 hours ahead. The target is
the sensor AQI itself, so no ug/m3 <-> AQI conversion is needed.

Plan, fixed in advance (do NOT change it after looking at test numbers):
    train : target time 11 Dec .. 28 Dec 2026  (the model may learn from this)
    gap   : 29 Dec 2026                        (dropped: 48h forecasts straddle the border)
    test  : target time 30 Dec .. 3 Jan 2027   (used ONCE, on or after 4 Jan 2027)

Commands (run in the project folder, venv on):
    python src/calibrate.py build   # join forecast log and sensors into one table
    python src/calibrate.py train   # fit on the training period only, save the models
    python src/calibrate.py test    # one-time final test, locked until the test window is complete

Models compared (per horizon):
    calibrated      small ridge regression: current sensor AQI, last-24h sensor mean,
                    our forecast, CAMS forecast, CAMS now, hour of day, city
    cams_cal        CAMS-only calibration: CAMS forecast, hour of day, city
                    (answers "is our extra information worth anything?")
    sensor_persist  "the sensor AQI stays as it is now" (the lazy guess on the sensor scale)

Inputs are taken from BEFORE the forecast was issued. The latest sensor reading used is at
least one hour older than the issue time, because sensors report late. A city average
changes slightly when stations are added (Naila Road joined Lahore on 13 Dec).
"""

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from evaluation import ROOT

LOG_PATH = ROOT / "data" / "forecasts" / "forecast_log.csv"
WAQI_PATH = ROOT / "data" / "raw" / "waqi_readings.csv"
TABLE_PATH = ROOT / "data" / "processed" / "calibration_table.parquet"
MODEL_DIR = ROOT / "models" / "calibration"
MODEL_PATH = MODEL_DIR / "v1.json"
DONE_PATH = MODEL_DIR / "test_done_v1.json"
REPORT_PATH = ROOT / "reports" / "calibration_v1_test_results.csv"

TRAIN_START = pd.Timestamp("2026-12-11", tz="UTC")
TRAIN_END = pd.Timestamp("2026-12-29", tz="UTC")  # exclusive; 29 Dec is the gap
VALID_START = pd.Timestamp("2026-12-26", tz="UTC")  # last 3 training days pick the ridge strength
TEST_START = pd.Timestamp("2026-12-30", tz="UTC")
TEST_END = pd.Timestamp("2027-01-04", tz="UTC")  # exclusive

HORIZONS = [6, 24, 48]
CITIES = ["faisalabad", "islamabad", "lahore", "rawalpindi"]
ALPHAS = [1.0, 10.0, 100.0]
SENSOR_TOLERANCE = pd.Timedelta(hours=3)
HIGH_AQI = 150.0  # "bad for everyone"
MIN_HIGH = 30  # fewest bad-air hours needed to report a bias
MIN_CITY_PAIRS = 30
MIN_TRAIN = 300
MIN_VALID = 50

RIDGE_FEATURES = [
    "sensor_now", "sensor_roll24", "cams_pm25", "lgbm_pm25",
    "persistence_pm25", "hour_sin", "hour_cos",
]
CAMS_FEATURES = ["cams_pm25", "hour_sin", "hour_cos"]

# Success rule, written down before the test. It is saved into models/calibration/v1.json.
RULE = {
    "text": (
        "WIN needs BOTH: (1) MAE at least 5% lower than the better of the two baselines "
        "(sensor_persist, cams_cal), and (2) mean error on bad-air hours (sensor AQI >= 150) "
        "not more than 5 AQI points more negative than cams_cal. "
        "LOSS = MAE at least 5% higher than the better baseline. Anything else is a TIE or PARTIAL. "
        "At least 200 test pairs per horizon are needed, otherwise 'too few pairs'."
    ),
    "mae_gain_required": 0.05,
    "loss_margin": 0.05,
    "bias_tolerance_aqi": 5.0,
    "min_test_pairs": 200,
}


def utc(series):
    """Parse to timezone-aware UTC with nanosecond resolution (merge keys must match)."""
    return pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")


# ------------------------------------------------------------------ build
def sensor_features():
    """City hourly mean AQI plus its trailing 24-hour mean, one row per city and hour."""
    df = pd.read_csv(WAQI_PATH)
    df["hour"] = pd.to_datetime(df["obs_time"], utc=True, errors="coerce").dt.floor("h")
    df["pm25_aqi"] = pd.to_numeric(df["pm25_aqi"], errors="coerce")
    df = df.dropna(subset=["hour", "pm25_aqi"])
    df = df[df["city"].isin(CITIES)]
    per_station = df.groupby(["city", "station_id", "hour"])["pm25_aqi"].mean().reset_index()
    hourly = per_station.groupby(["city", "hour"])["pm25_aqi"].mean().reset_index()

    parts = []
    for city, g in hourly.groupby("city"):
        s = g.set_index("hour")["pm25_aqi"].sort_index()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
        roll = s.rolling(24, min_periods=12).mean()
        d = pd.DataFrame(
            {"city": city, "time": s.index, "sensor_aqi": s.to_numpy(), "sensor_roll24": roll.to_numpy()}
        )
        parts.append(d.dropna(subset=["sensor_aqi"]))
    out = pd.concat(parts, ignore_index=True)
    out["time"] = utc(out["time"])
    return out


def build():
    log = pd.read_csv(LOG_PATH)
    log["issued"] = utc(log["issued_at_utc"])
    log["target_time"] = utc(log["target_time_utc"])
    sens = sensor_features()

    # Outcome: what the sensors said at the target hour
    outcome = sens[["city", "time", "sensor_aqi"]].rename(columns={"time": "target_time"})
    df = log.merge(outcome, on=["city", "target_time"], how="inner")
    n_with_outcome = len(df)

    # Inputs known before issue: latest sensor value at least 1 hour before the issue time
    known = sens.rename(columns={"time": "sensor_time", "sensor_aqi": "sensor_now"})
    df["issued_lag"] = df["issued"] - pd.Timedelta(hours=1)
    df = pd.merge_asof(
        df.sort_values("issued_lag"), known.sort_values("sensor_time"),
        left_on="issued_lag", right_on="sensor_time", by="city",
        direction="backward", tolerance=SENSOR_TOLERANCE,
    )
    df = df.dropna(subset=["sensor_now", "sensor_roll24"]).copy()

    local = df["target_time"].dt.tz_convert("Asia/Karachi")
    df["hour_sin"] = np.sin(2 * np.pi * local.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * local.dt.hour / 24)

    keep = [
        "issued", "city", "horizon_h", "target_time", "sensor_aqi", "sensor_now", "sensor_roll24",
        "lgbm_pm25", "cams_pm25", "persistence_pm25", "roll24_pm25", "hour_sin", "hour_cos",
    ]
    df = df[keep].sort_values(["target_time", "city", "horizon_h"]).reset_index(drop=True)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLE_PATH, index=False)

    print(f"forecasts with a sensor outcome: {n_with_outcome}")
    print(f"rows kept (sensor values before issue time also available): {len(df)}")
    print(f"target times: {df['target_time'].min()} to {df['target_time'].max()}")
    print("\nrows per horizon and period:")
    period = np.where(
        (df["target_time"] >= TRAIN_START) & (df["target_time"] < TRAIN_END), "train",
        np.where((df["target_time"] >= TEST_START) & (df["target_time"] < TEST_END), "test", "gap/other"),
    )
    print(pd.crosstab(df["horizon_h"], period).to_string())
    print(f"\nSaved {TABLE_PATH}")


# ------------------------------------------------------------------ ridge helpers
def design(df, numeric):
    X = df[numeric].astype(float).copy()
    for c in CITIES:
        X[f"city_{c}"] = (df["city"] == c).astype(float)
    return X


def fit_ridge(X, y, alpha):
    mean = X.mean()
    std = X.std(ddof=0).replace(0, 1.0)
    Z = ((X - mean) / std).to_numpy()
    y_mean = float(np.mean(y))
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z.T @ (np.asarray(y, float) - y_mean))
    return {
        "features": list(X.columns), "mean": [float(v) for v in mean], "std": [float(v) for v in std],
        "coef": [float(v) for v in coef], "intercept": y_mean, "alpha": alpha,
    }


def predict(model, X):
    Z = (X[model["features"]].to_numpy(float) - np.array(model["mean"])) / np.array(model["std"])
    return np.clip(model["intercept"] + Z @ np.array(model["coef"]), 0, 500)


def choose_alpha(fit, val, numeric):
    best = None
    for a in ALPHAS:
        m = fit_ridge(design(fit, numeric), fit["sensor_aqi"], a)
        err = float(np.mean(np.abs(predict(m, design(val, numeric)) - val["sensor_aqi"].to_numpy())))
        if best is None or err < best[1]:
            best = (a, err)
    return best


# ------------------------------------------------------------------ train
def train():
    if not TABLE_PATH.exists():
        sys.exit("Run 'python src/calibrate.py build' first.")
    df = pd.read_parquet(TABLE_PATH)
    tr = df[(df["target_time"] >= TRAIN_START) & (df["target_time"] < TRAIN_END)]
    print(f"training period rows: {len(tr)} (targets {tr['target_time'].min()} to {tr['target_time'].max()})")
    print("The test period is not read in this step.\n")

    models, rows = {}, []
    for h in HORIZONS:
        d = tr[tr["horizon_h"] == h]
        fit, val = d[d["target_time"] < VALID_START], d[d["target_time"] >= VALID_START]
        if len(fit) < MIN_TRAIN or len(val) < MIN_VALID:
            sys.exit(f"{h}h: too little training data (fit {len(fit)}, validation {len(val)}).")

        a_ridge, v_ridge = choose_alpha(fit, val, RIDGE_FEATURES)
        a_cams, v_cams = choose_alpha(fit, val, CAMS_FEATURES)
        v_persist = float(np.mean(np.abs(val["sensor_now"] - val["sensor_aqi"])))

        # Refit on the whole training period with the chosen strength
        ridge = fit_ridge(design(d, RIDGE_FEATURES), d["sensor_aqi"], a_ridge)
        cams_cal = fit_ridge(design(d, CAMS_FEATURES), d["sensor_aqi"], a_cams)
        models[str(h)] = {"ridge": ridge, "cams_cal": cams_cal, "n_train": int(len(d))}
        rows.append(
            {"horizon_h": h, "n_fit": len(fit), "n_valid": len(val), "alpha": a_ridge,
             "valid_MAE_calibrated": v_ridge, "valid_MAE_cams_cal": v_cams, "valid_MAE_sensor_persist": v_persist}
        )

    print("Validation inside the training period (last 3 training days, AQI units, lower is better):")
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    print("\nWhat the calibrated model relies on (standardised weights, biggest first):")
    for h in HORIZONS:
        m = models[str(h)]["ridge"]
        w = pd.Series(m["coef"], index=m["features"]).sort_values(key=np.abs, ascending=False).head(5)
        print(f"  {h}h: " + ", ".join(f"{k} {v:+.1f}" for k, v in w.items()))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_period": [TRAIN_START.isoformat(), TRAIN_END.isoformat()],
        "test_period": [TEST_START.isoformat(), TEST_END.isoformat()],
        "target": "city mean sensor AQI (WAQI) at the target hour",
        "success_rule": RULE,
        "horizons": models,
    }
    MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {MODEL_PATH} (this also locks the success rule).")
    print("Do not retrain or change anything after you see test numbers.")


# ------------------------------------------------------------------ test
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    high = y >= HIGH_AQI
    ok = high.sum() >= MIN_HIGH
    return {
        "MAE": float(np.mean(np.abs(p - y))),
        "n_high": int(high.sum()),
        "bias_high": float(np.mean(p[high] - y[high])) if ok else np.nan,
        "MAE_high": float(np.mean(np.abs(p[high] - y[high]))) if ok else np.nan,
    }


def spearman_within_city(g, col):
    vals = []
    for _, c in g.groupby("city"):
        if len(c) >= MIN_CITY_PAIRS and c[col].nunique() > 1 and c["sensor_aqi"].nunique() > 1:
            vals.append(c[col].corr(c["sensor_aqi"], method="spearman"))
    return float(np.mean(vals)) if vals else np.nan


def verdict(m_cal, m_cams, m_per, n):
    best = min(m_cams["MAE"], m_per["MAE"])
    if n < RULE["min_test_pairs"]:
        return "too few pairs"
    gain_ok = m_cal["MAE"] <= (1 - RULE["mae_gain_required"]) * best
    if m_cal["MAE"] >= (1 + RULE["loss_margin"]) * best:
        return "LOSS"
    if gain_ok:
        if np.isnan(m_cal["bias_high"]) or np.isnan(m_cams["bias_high"]):
            return "PARTIAL (too few bad-air hours to judge smog days)"
        if m_cal["bias_high"] >= m_cams["bias_high"] - RULE["bias_tolerance_aqi"]:
            return "WIN"
        return "PARTIAL (more accurate overall, but smog days are forecast lower)"
    return "TIE"


def test(force=False, rerun=False):
    if not MODEL_PATH.exists():
        sys.exit("Train first: python src/calibrate.py train")
    if DONE_PATH.exists() and not rerun:
        sys.exit(f"The final test was already run ({DONE_PATH.name}). Running it again after seeing "
                 "results is peeking. Use --rerun only for a bug fix, and say so in the README.")
    if not TABLE_PATH.exists():
        sys.exit("Run 'python src/calibrate.py build' first (after git pull --rebase).")

    payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    df = pd.read_parquet(TABLE_PATH)
    last = df["target_time"].max()
    if last < TEST_END - pd.Timedelta(hours=3) and not force:
        sys.exit(f"Test window is not complete. Newest data is from {last}; the test needs data until "
                 f"{TEST_END - pd.Timedelta(hours=1)}. After 4 Jan: git pull --rebase, build, then test. "
                 "(Use --force only if a collector gap makes the window impossible, and say so.)")

    te = df[(df["target_time"] >= TEST_START) & (df["target_time"] < TEST_END)]
    print(f"test rows: {len(te)}  targets {te['target_time'].min()} to {te['target_time'].max()}")
    print(f"models trained at {payload['trained_at_utc']}\n")
    print("Success rule (locked before the test):\n  " + payload["success_rule"]["text"] + "\n")

    mae_rows, high_rows, corr_rows, city_rows, verdicts = [], [], [], [], []
    for h in HORIZONS:
        g = te[te["horizon_h"] == h].copy()
        m = payload["horizons"][str(h)]
        g["calibrated"] = predict(m["ridge"], design(g, RIDGE_FEATURES))
        g["cams_cal"] = predict(m["cams_cal"], design(g, CAMS_FEATURES))
        g["sensor_persist"] = g["sensor_now"]
        res = {k: metrics(g["sensor_aqi"], g[k]) for k in ["calibrated", "cams_cal", "sensor_persist"]}
        best = min(res["cams_cal"]["MAE"], res["sensor_persist"]["MAE"])
        mae_rows.append(
            {"horizon_h": h, "n": len(g), **{k: v["MAE"] for k, v in res.items()},
             "gain_vs_best_baseline_%": 100 * (1 - res["calibrated"]["MAE"] / best)}
        )
        high_rows.append(
            {"horizon_h": h, "n_bad_air_hours": res["calibrated"]["n_high"],
             **{f"bias_{k}": v["bias_high"] for k, v in res.items()},
             **{f"MAE_high_{k}": v["MAE_high"] for k, v in res.items()}}
        )
        corr_rows.append(
            {"horizon_h": h, **{k: spearman_within_city(g, k) for k in ["calibrated", "cams_cal", "sensor_persist"]},
             "raw_cams": spearman_within_city(g, "cams_pm25"), "raw_ours": spearman_within_city(g, "lgbm_pm25")}
        )
        for city, c in g.groupby("city"):
            city_rows.append(
                {"horizon_h": h, "city": city, "n": len(c),
                 **{k: metrics(c["sensor_aqi"], c[k])["MAE"] for k in ["calibrated", "cams_cal", "sensor_persist"]}}
            )
        verdicts.append({"horizon_h": h, "n": len(g),
                         "verdict": verdict(res["calibrated"], res["cams_cal"], res["sensor_persist"], len(g))})

    out = {
        "1) MAE against the real sensors (AQI points, lower is better)": pd.DataFrame(mae_rows),
        "2) Bad-air hours (sensor AQI >= 150); negative bias = forecast too low": pd.DataFrame(high_rows),
        "3) Rank correlation with sensors, within city (higher is better)": pd.DataFrame(corr_rows),
        "4) MAE per city": pd.DataFrame(city_rows),
        "5) VERDICT by the locked rule": pd.DataFrame(verdicts),
    }
    for title, table in out.items():
        print(title)
        print(table.round(2).to_string(index=False, na_rep="-"), "\n")

    REPORT_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame(mae_rows).merge(pd.DataFrame(verdicts), on=["horizon_h", "n"]).to_csv(REPORT_PATH, index=False)
    DONE_PATH.write_text(
        json.dumps({"test_run_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}), encoding="utf-8"
    )
    print(
        "Honest limits:\n"
        "  - 5 test days are one weather pattern, so this is an EARLY result (v1).\n"
        "  - Hourly forecasts overlap, so the pairs are not fully independent.\n"
        "  - City averages depend on which stations reported in that hour.\n"
        "  - Repeat with about 4 weeks of data (around 8-15 Jan) for the final README number."
    )


def main():
    args = sys.argv[1:]
    if not args or args[0] not in {"build", "train", "test"}:
        sys.exit(__doc__)
    if args[0] == "build":
        build()
    elif args[0] == "train":
        train()
    else:
        test(force="--force" in args, rerun="--rerun" in args)


if __name__ == "__main__":
    main()