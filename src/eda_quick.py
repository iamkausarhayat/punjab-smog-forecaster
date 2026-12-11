"""Quick EDA on the Open-Meteo history: prints key tables and saves figures
to reports/figures/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(ROOT / "data" / "raw" / "openmeteo_history.parquet")
df["time"] = pd.to_datetime(df["time"], utc=True)
print("Shape:", df.shape)

# 1) When is boundary_layer_height missing?
missing = df[df["boundary_layer_height"].isna()]
print("\nMissing boundary_layer_height by city:")
print(missing.groupby("city")["time"].agg(["count", "min", "max"]))

# 2) Monthly mean model PM2.5 for all cities
monthly = (
    df.set_index("time")
    .groupby("city")["model_pm2_5"]
    .resample("MS")
    .mean()
    .unstack(0)
)
ax = monthly.plot(figsize=(12, 5), title="Monthly mean model PM2.5")
ax.set_ylabel("PM2.5 (ug/m3)")
plt.tight_layout()
plt.savefig(FIG_DIR / "monthly_pm25.png", dpi=120)
plt.close()

# 3) Lahore: seasonality by month and by hour
lahore = df[df["city"] == "lahore"].copy()
lahore["hour"] = lahore["time"].dt.hour
lahore["month"] = lahore["time"].dt.month

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
lahore.groupby("month")["model_pm2_5"].mean().plot(
    kind="bar", ax=axes[0], title="Lahore: mean PM2.5 by month"
)
lahore.groupby("hour")["model_pm2_5"].mean().plot(
    ax=axes[1], title="Lahore: mean PM2.5 by hour (UTC)"
)
plt.tight_layout()
plt.savefig(FIG_DIR / "lahore_seasonality.png", dpi=120)
plt.close()

# 4) Correlation of weather variables with model PM2.5 (Lahore)
cols = [
    "model_pm2_5",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
    "boundary_layer_height",
    "precipitation",
]
print("\nCorrelation with model_pm2_5 (Lahore):")
print(lahore[cols].corr()["model_pm2_5"].sort_values().round(2))

print("\nMean PM2.5 by month (Lahore):")
print(lahore.groupby("month")["model_pm2_5"].mean().round(1))

print(f"\nFigures saved to {FIG_DIR}")