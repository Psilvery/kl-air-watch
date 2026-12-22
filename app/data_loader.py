"""Load the hourly data and build the daily summary used by the pages."""
import pandas as pd

from config import COL, HOURLY_FILE, category_of


def load_hourly(path=HOURLY_FILE) -> pd.DataFrame:
    return prepare(pd.read_csv(path))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the helper columns the pages use (time, date, hour) to any hourly table."""
    df = df.copy()
    df["time"] = pd.to_datetime(df[COL["time"]])
    df = df.sort_values("time").reset_index(drop=True)
    df["date"] = df["time"].dt.normalize()
    df["hour"] = df["time"].dt.hour
    df["api"] = df[COL["api"]].astype(float)
    df["dominant"] = df[COL["dominant"]].astype(str)
    return df


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per day: highest and mean API, the hour of the peak and the pollutant behind it."""
    by_day = hourly.groupby("date")
    peak_rows = hourly.loc[by_day["api"].idxmax()].set_index("date")    # the hour with the highest API each day
    daily = pd.DataFrame({
        "api_max": by_day["api"].max(),
        "api_mean": by_day["api"].mean(),
        "peak_hour": peak_rows["hour"],
        "dominant_at_peak": peak_rows["dominant"],
        "hours_unhealthy": (hourly["api"] > 100).groupby(hourly["date"]).sum().astype(int),
    })
    daily["category"] = [category_of(value)[0] for value in daily["api_max"]]
    return daily
