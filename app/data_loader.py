"""Read the hourly study data and make the daily summary used by the pages."""
import pandas as pd

from config import HOURLY_FILE, category_of


def load_hourly():
    return add_time_columns(pd.read_csv(HOURLY_FILE))


def add_time_columns(table):
    table = table.copy()
    table["time"] = pd.to_datetime(table["time_myt"])
    table = table.sort_values("time").reset_index(drop=True)
    table["date"] = table["time"].dt.normalize()
    table["hour"] = table["time"].dt.hour
    return table


def daily_summary(hourly):
    by_day = hourly.groupby("date")
    peak_rows = hourly.loc[by_day["api"].idxmax()].set_index("date")
    daily = pd.DataFrame({
        "api_max": by_day["api"].max(),
        "api_mean": by_day["api"].mean(),
        "peak_hour": peak_rows["hour"],
        "dominant_at_peak": peak_rows["dominant"],
    })
    daily["category"] = [category_of(value)[0] for value in daily["api_max"]]
    return daily
