"""
Forecast the next 24 hours from the latest Open-Meteo data, and compare the forecasts made at 23:00
over the past days with what actually happened. Same code as the first page of the app.

Run in the 04_Data_Product folder:
    python tools/forecast_tomorrow.py           # print the results
    python tools/forecast_tomorrow.py --save    # also save them, and the downloaded data, as CSV files in forecast_log/
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import live_data  # noqa: E402  (needs the app folder on the path first)
import predictor  # noqa: E402
from config import category_of  # noqa: E402

table = live_data.get_latest()
print(f"Downloaded {len(table)} hours, up to {table['time_myt'].max():%Y-%m-%d %H:%M} Malaysia time\n")

fc = predictor.forecast_next_24h(table)
print(f"Highest API expected from {fc['window_start']:%a %d %b %H:%M} to {fc['window_end']:%a %d %b %H:%M}:")
for name, value in fc["forecasts"].items():
    print(f"  {name:<24}{value:7.1f}   {category_of(value)[0]}")

check = predictor.daily_check(table)
print("\nForecast made at 23:00 the evening before vs the day's highest API:")
print(check.round(1).to_string(index=False))
models = [c for c in check.columns if c not in ("date", "actual")]
print("\nAverage error over these days (API points):")
for name in models:
    print(f"  {name:<24}{(check[name] - check['actual']).abs().mean():7.1f}")

if "--save" in sys.argv:
    folder = ROOT / "forecast_log"
    folder.mkdir(exist_ok=True)
    stamp = f"{fc['issued_at']:%Y%m%d_%H%M}"
    forecast = pd.DataFrame({"issued_at": fc["issued_at"], "window_start": fc["window_start"],
                             "window_end": fc["window_end"], "model": list(fc["forecasts"]),
                             "highest_api_next_24h": list(fc["forecasts"].values())})
    forecast.to_csv(folder / f"forecast_{stamp}.csv", index=False)
    check.to_csv(folder / f"daily_check_{stamp}.csv", index=False)
    table.to_csv(folder / f"live_data_{stamp}.csv", index=False)      # the downloaded hours, to check later
    print(f"\nSaved forecast_{stamp}.csv, daily_check_{stamp}.csv and live_data_{stamp}.csv in {folder}")
