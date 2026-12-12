"""Evaluate simple baselines on the validation and test periods."""

import pandas as pd

from evaluation import HORIZONS, ROOT, get_period, load_features, score

BASELINES = {
    "persistence": "pm25_now",
    "rolling_mean_24h": "pm25_roll_mean_24h",
}


def main():
    df = load_features()
    for name in ["train", "valid", "extra", "test"]:
        part = get_period(df, name)
        print(f"{name}: {len(part)} rows, {part['time'].min()} to {part['time'].max()}")

    rows = []
    for period_name in ["valid", "test"]:
        part = get_period(df, period_name)
        for baseline, column in BASELINES.items():
            for h in HORIZONS:
                metrics = score(part[f"target_{h}h"], part[column])
                rows.append(
                    {"period": period_name, "baseline": baseline, "horizon": f"{h}h", **metrics}
                )

    results = pd.DataFrame(rows).round(2)
    print()
    print(results.to_string(index=False))

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    results.to_csv(out_dir / "baseline_results.csv", index=False)
    print(f"\nSaved to {out_dir / 'baseline_results.csv'}")


if __name__ == "__main__":
    main()