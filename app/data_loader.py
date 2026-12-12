"""Load the hourly data and build the daily summary used by the pages."""
import pandas as pd

from config import COL, HOURLY_FILE, category_of


def load_hourly(path=HOURLY_FILE) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df[COL["time"]])
    df = df.sort_values("time").reset_index(drop=True)
    df["date"] = df["time"].dt.normalize()
    df["hour"] = df["time"].dt.hour
    df["api"] = df[COL["api"]].astype(float)
    df["dominant"] = df[COL["dominant"]].astype(str)
    return df


def daily_summary(h: pd.DataFrame) -> pd.DataFrame:
    g = h.groupby("date")
    d = pd.DataFrame({
        "api_max": g["api"].max(),
        "api_mean": g["api"].mean(),
        "peak_hour": h.loc[g["api"].idxmax(), ["date", "hour"]].set_index("date")["hour"],
        "dominant_at_peak": h.loc[g["api"].idxmax(), ["date", "dominant"]].set_index("date")["dominant"],
        "hours_unhealthy": g["api"].apply(lambda s: int((s > 100).sum())),
    })
    d["category"] = [category_of(v)[0] for v in d["api_max"]]
    return d
