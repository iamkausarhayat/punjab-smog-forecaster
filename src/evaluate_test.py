"""Final evaluation on the held-out test period (Nov 2025 - Feb 2026).

Run this once. The number of trees per horizon was chosen with early stopping
on the validation period. Final models are refit on train + valid + extra and
scored on the untouched test period. Do not tune anything based on these numbers.
"""

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import HIGH_THRESHOLD, HORIZONS, ROOT, get_period, load_features, score
from train_lgbm import BEST_BASELINE, DROP_COLS, PARAMS

# Best iteration per horizon from the validation run (lgbm_future_wx)
N_TREES = {6: 504, 24: 278, 48: 544}

REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
ERR_COLS = ["abs_err_base", "abs_err_model"]


def bias_high(y_true, y_pred):
    """Mean error (pred - actual) on high-pollution hours; negative = under-prediction."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    high = y_true >= HIGH_THRESHOLD
    return float(np.mean(y_pred[high] - y_true[high])) if high.any() else np.nan


def plot_smog_peak(preds, city="lahore"):
    """Plot actual vs predicted PM2.5 around the worst week in the test period."""
    d24 = preds[(preds["city"] == city) & (preds["horizon"] == 24)].copy()
    d24["target_time"] = d24["time"] + pd.Timedelta(hours=24)
    daily = d24.set_index("target_time")["y_true"].resample("D").mean()
    peak = daily.idxmax()
    start, end = peak - pd.Timedelta(days=7), peak + pd.Timedelta(days=7)

    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(13, 10), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        d = preds[(preds["city"] == city) & (preds["horizon"] == h)].copy()
        d["target_time"] = d["time"] + pd.Timedelta(hours=h)
        d = d.set_index("target_time").sort_index().loc[start:end]
        ax.plot(d.index, d["y_true"], label="actual", color="black")
        ax.plot(d.index, d["y_pred"], label="lightgbm")
        ax.plot(d.index, d["y_base"], label="baseline", alpha=0.6)
        ax.set_title(f"{city.title()}: forecast made {h}h ahead")
        ax.set_ylabel("PM2.5 (ug/m3)")
        ax.legend(loc="upper left")
    plt.tight_layout()
    path = FIG_DIR / f"test_smog_peak_{city}.png"
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\nFigure saved to {path} (peak day: {peak.date()})")


def main():
    df = load_features()
    df["city"] = df["city"].astype("category")
    all_features = [c for c in df.columns if c not in DROP_COLS]
    base_features = [c for c in all_features if not c.startswith("wx_")]

    fit_df = pd.concat([get_period(df, p) for p in ["train", "valid", "extra"]])
    test = get_period(df, "test")
    print(f"fit rows: {len(fit_df)}, test rows: {len(test)}")
    print(f"test period: {test['time'].min()} to {test['time'].max()}")

    REPORTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    frames, rows = [], []
    for h in HORIZONS:
        target = f"target_{h}h"
        future = [c for c in all_features if c.startswith("wx_") and c.endswith(f"_in_{h}h")]
        features = base_features + future

        model = lgb.LGBMRegressor(**{**PARAMS, "n_estimators": N_TREES[h]})
        model.fit(fit_df[features], fit_df[target])

        pred = model.predict(test[features])
        base = test[BEST_BASELINE[h]].to_numpy()
        y = test[target].to_numpy()

        for name, p in [("best_baseline", base), ("lightgbm", pred)]:
            rows.append(
                {"horizon": f"{h}h", "model": name, **score(y, p), "bias_high": bias_high(y, p)}
            )

        frames.append(
            pd.DataFrame(
                {
                    "time": test["time"].reset_index(drop=True),
                    "city": test["city"].astype(str).reset_index(drop=True),
                    "horizon": h,
                    "y_true": y,
                    "y_pred": pred,
                    "y_base": base,
                }
            )
        )

    results = pd.DataFrame(rows).round(2)
    print("\nTest results:")
    print(results.to_string(index=False))
    results.to_csv(REPORTS_DIR / "test_results.csv", index=False)

    preds = pd.concat(frames, ignore_index=True)
    preds["abs_err_model"] = (preds["y_pred"] - preds["y_true"]).abs()
    preds["abs_err_base"] = (preds["y_base"] - preds["y_true"]).abs()
    preds["error"] = preds["y_pred"] - preds["y_true"]

    by_city = preds.groupby(["horizon", "city"])[ERR_COLS].mean().round(2)
    print("\nMAE by city (baseline vs lightgbm):")
    print(by_city.to_string())
    by_city.to_csv(REPORTS_DIR / "test_by_city.csv")

    preds["month"] = preds["time"].dt.strftime("%Y-%m")
    by_month = preds.groupby(["horizon", "month"])[ERR_COLS].mean().round(2)
    print("\nMAE by month (baseline vs lightgbm):")
    print(by_month.to_string())

    preds["level"] = pd.cut(
        preds["y_true"],
        [0, 50, 100, 150, 1000],
        labels=["<50", "50-100", "100-150", ">150"],
    )
    by_level = (
        preds.groupby(["horizon", "level"], observed=True)["error"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "mean_error"})
        .round(1)
    )
    print("\nMean error (pred - actual) by actual PM2.5 level:")
    print(by_level.to_string())

    plot_smog_peak(preds)


if __name__ == "__main__":
    main()