"""
The 29 model features, built exactly as in M2's notebook
M3's R script builds the same 29 features, so both models use this code.

Every feature uses only hour t and earlier, so a forecast made at hour t never sees the future.
Input: one row per hour, without gaps.
"""
import numpy as np
import pandas as pd

TIME_COL = "time_myt"
CURRENT_FEATURES = ["api", "pm25", "pm10", "o3", "no2", "so2", "co", "aod",
                    "temp", "rh", "wind", "pressure", "cloud", "vis"]


def build_features(table):
    table = table.copy()
    table[TIME_COL] = pd.to_datetime(table[TIME_COL])
    table = table.sort_values(TIME_COL).reset_index(drop=True)

    # 14 values of the current hour
    X = table[CURRENT_FEATURES].astype(float).copy()
    # 5 earlier API values
    for lag in [1, 3, 6, 12, 24]:
        X[f"api_lag{lag}"] = table["api"].shift(lag)
    # 7 summaries of the past 6 or 24 hours
    X["api_max24"] = table["api"].rolling(24).max()
    X["api_mean24"] = table["api"].rolling(24).mean()
    X["api_mean6"] = table["api"].rolling(6).mean()
    X["o3_max24"] = table["o3"].rolling(24).max()
    X["pm25_max24"] = table["pm25"].rolling(24).max()
    X["precip6"] = table["precip"].rolling(6).sum()
    X["precip24"] = table["precip"].rolling(24).sum()
    # 3 calendar features: the hour as a point on a circle, so that 23:00 is close to 00:00, and the weekend
    X["hr_sin"] = np.sin(2 * np.pi * table["hour_myt"] / 24)
    X["hr_cos"] = np.cos(2 * np.pi * table["hour_myt"] / 24)
    X["is_weekend"] = (table[TIME_COL].dt.dayofweek >= 5).astype(int)

    X.index = table[TIME_COL]
    return X
