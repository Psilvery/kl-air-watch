"""
The 29 model features agreed by M2 / M3, built exactly as in
03_Model_Building/M2/M2_linear_regression_v2.ipynb (cell "2. Build the 29 agreed features").

Every feature uses only hour t and earlier, so a forecast made at hour t never sees the future.
Input: an hourly table (one row per hour, consecutive, sorted by time) with REQUIRED_COLUMNS,
as in 01_Data_Preprocessing/hourly_api_weather_v2.csv.

M3's R script (updated 22 Dec 2026) builds the same 29 features, so one function serves both models:
the XGBoost model file reproduces all 447 of M3's test predictions with these features.
"""
import numpy as np
import pandas as pd

TIME_COL = "time_myt"
CURRENT_FEATURES = ["api", "pm25", "pm10", "o3", "no2", "so2", "co", "aod",
                    "temp", "rh", "wind", "pressure", "cloud", "vis"]
REQUIRED_COLUMNS = [TIME_COL, "hour_myt", "precip"] + CURRENT_FEATURES
MIN_HOURS = 25  # api_lag24 at hour t needs hours t-24 ... t


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 29 features for every hour (rows without full history contain NaN)."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    t = pd.to_datetime(df[TIME_COL])
    X = df[CURRENT_FEATURES].astype(float).copy()
    for lag in [1, 3, 6, 12, 24]:
        X[f"api_lag{lag}"] = df["api"].shift(lag)
    X["api_max24"] = df["api"].rolling(24).max()
    X["api_mean24"] = df["api"].rolling(24).mean()
    X["api_mean6"] = df["api"].rolling(6).mean()
    X["o3_max24"] = df["o3"].rolling(24).max()
    X["pm25_max24"] = df["pm25"].rolling(24).max()
    X["precip6"] = df["precip"].rolling(6).sum()
    X["precip24"] = df["precip"].rolling(24).sum()
    X["hr_sin"] = np.sin(2 * np.pi * df["hour_myt"] / 24)
    X["hr_cos"] = np.cos(2 * np.pi * df["hour_myt"] / 24)
    X["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
    X.index = t
    return X


def check_input(df: pd.DataFrame) -> list:
    """Problems that stop a forecast from this table (empty list = usable)."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    t = pd.to_datetime(df[TIME_COL], errors="coerce")
    if t.isna().any():
        problems.append(f"{int(t.isna().sum())} rows have an unreadable {TIME_COL}")
        return problems
    t = t.sort_values()
    if len(t) < MIN_HOURS:
        problems.append(f"needs at least {MIN_HOURS} consecutive hours, got {len(t)}")
    tail = t.iloc[-MIN_HOURS:]
    if len(tail) >= 2 and not (tail.diff().dropna() == pd.Timedelta(hours=1)).all():
        problems.append(f"the last {MIN_HOURS} rows must be consecutive hours with no gaps or duplicates")
    last = df.assign(_t=pd.to_datetime(df[TIME_COL])).sort_values("_t").tail(MIN_HOURS)
    na = [c for c in REQUIRED_COLUMNS if last[c].isna().any()]
    if na:
        problems.append(f"empty values in the last {MIN_HOURS} hours: {', '.join(na)}")
    return problems
