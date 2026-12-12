"""Train LightGBM per horizon, with and without future-weather features.

Early stopping uses the validation period. The test period is NOT touched here.
In this proxy setup the future weather is the actual (ERA5) weather, i.e. a
"perfect forecast", so the gain from it is an upper bound.
"""

import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluation import HORIZONS, ROOT, get_period, load_features, score

# LightGBM renamed eval_set in newer versions; the old name still works.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
TARGET_COLS = [f"target_{h}h" for h in HORIZONS]
DROP_COLS = ["time"] + TARGET_COLS

# Best baseline per horizon, from reports/baseline_results.csv (validation)
BEST_BASELINE = {6: "pm25_roll_mean_24h", 24: "pm25_now", 48: "pm25_now"}

PARAMS = dict(
    objective="regression",
    metric="l1",
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)


def fit_predict(train, valid, features, target):
    """Fit one model with early stopping on validation and return it with predictions."""
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(
        train[features],
        train[target],
        eval_set=[(valid[features], valid[target])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model, model.predict(valid[features])


def main():
    df = load_features()
    df["city"] = df["city"].astype("category")
    city_categories = list(df["city"].cat.categories)
    all_features = [c for c in df.columns if c not in DROP_COLS]
    base_features = [c for c in all_features if not c.startswith("wx_")]

    train = get_period(df, "train")
    valid = get_period(df, "valid")
    print(f"train rows: {len(train)}, valid rows: {len(valid)}")

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    rows = []

    for h in HORIZONS:
        target = f"target_{h}h"
        future = [c for c in all_features if c.startswith("wx_") and c.endswith(f"_in_{h}h")]
        variants = {
            "lgbm_no_future_wx": base_features,
            "lgbm_future_wx": base_features + future,
        }

        base_scores = score(valid[target], valid[BEST_BASELINE[h]])
        rows.append({"horizon": f"{h}h", "model": "best_baseline", **base_scores})

        for name, features in variants.items():
            model, pred = fit_predict(train, valid, features, target)
            s = score(valid[target], pred)
            # How far the model is from simply copying the current value
            s["gap_to_persistence"] = float(np.mean(np.abs(pred - valid["pm25_now"])))
            rows.append({"horizon": f"{h}h", "model": name, **s})

            gain = 100 * (1 - s["MAE"] / base_scores["MAE"])
            print(f"\n{h}h {name}: best_iter={model.best_iteration_}, MAE gain vs baseline = {gain:.1f}%")

            if name == "lgbm_future_wx":
                importance = pd.Series(
                    model.booster_.feature_importance(importance_type="gain"), index=features
                ).sort_values(ascending=False)
                print("Top features:")
                print((100 * importance / importance.sum()).head(8).round(1).to_string())
                joblib.dump(
                    {"model": model, "features": features, "city_categories": city_categories},
                    MODELS_DIR / f"lgbm_{h}h.joblib",
                )

    results = pd.DataFrame(rows).round(2)
    print("\nValidation results:")
    print(results.to_string(index=False))
    results.to_csv(REPORTS_DIR / "lgbm_valid_results.csv", index=False)


if __name__ == "__main__":
    main()