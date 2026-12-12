"""Train the production models on ALL available proxy data and save them.

Unlike train_lgbm.py there is no hold-out here: the number of trees per horizon
comes from the validation runs (early stopping), and every row, including the
test period, is used for fitting. Scores computed on this data are in-sample and
must not be reported as model quality; use reports/test_results.csv for that.

Output (committed to git so that GitHub Actions can load it):
    models/production/lgbm_{6,24,48}h.txt   LightGBM native model files
    models/production/metadata.json         features, categories, training info
"""

import json
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np

from evaluation import HORIZONS, ROOT, load_features, score
from train_lgbm import DROP_COLS, PARAMS

TARGET_COL = "model_pm2_5"  # proxy target; must match build_features.py
# Trees per horizon from validation early stopping (same values as evaluate_test.py)
N_TREES = {6: 504, 24: 278, 48: 544}

OUT_DIR = ROOT / "models" / "production"


def main():
    df = load_features()
    df["city"] = df["city"].astype("category")
    city_categories = list(df["city"].cat.categories)
    all_features = [c for c in df.columns if c not in DROP_COLS]
    base_features = [c for c in all_features if not c.startswith("wx_")]
    print(f"training rows: {len(df)}, from {df['time'].min()} to {df['time'].max()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lightgbm_version": lgb.__version__,
        "data_start": df["time"].min().isoformat(),
        "data_end": df["time"].max().isoformat(),
        "training_rows": int(len(df)),
        "target": f"{TARGET_COL} (proxy: CAMS model estimate, not a sensor)",
        "city_categories": city_categories,
        "horizons": {},
    }

    for h in HORIZONS:
        target = f"target_{h}h"
        future = [c for c in all_features if c.startswith("wx_") and c.endswith(f"_in_{h}h")]
        features = base_features + future

        model = lgb.LGBMRegressor(**{**PARAMS, "n_estimators": N_TREES[h]})
        model.fit(df[features], df[target])

        path = OUT_DIR / f"lgbm_{h}h.txt"
        model.booster_.save_model(str(path))

        # Round-trip check: the saved file must reproduce the in-memory predictions
        sample = df[features].tail(2000)
        reloaded = lgb.Booster(model_file=str(path))
        max_diff = float(np.abs(model.predict(sample) - reloaded.predict(sample)).max())
        in_sample_mae = score(df[target], model.predict(df[features]))["MAE"]
        size_kb = path.stat().st_size / 1024
        print(
            f"{h}h: trees={N_TREES[h]}, file={size_kb:.0f} KB, "
            f"reload max diff={max_diff:.2e}, in-sample MAE={in_sample_mae:.2f} (not a real score)"
        )

        meta["horizons"][str(h)] = {
            "model_file": path.name,
            "n_trees": N_TREES[h],
            "features": features,
        }

    meta_path = OUT_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved models and metadata to {OUT_DIR}")


if __name__ == "__main__":
    main()