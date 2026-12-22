"""
Forecasts for the app: at hour t, the HIGHEST API in the next 24 hours (t+1 ... t+24).

Three forecasts are made from the same hourly table:
  Ridge        main model (M2; chosen by training-period cross-validation, confirmed by M3)
  XGBoost      M3's tree model; catches more high-pollution hours, so it is used for alerts
  Persistence  baseline: the highest API in the past 24 hours

Both model files are plain JSON, so the app needs no scikit-learn or xgboost library:
  models/M2_ridge_v2.json   standardised linear model: intercept + sum(coef * (x - mean) / scale)
  models/M3_xgb_final.json  XGBoost's own JSON file saved by M3's R script; predicted by walking
                            each of its 100 trees (same rule as XGBoost: go left if value < split)
Both were checked against the modelling team's 447 test predictions: Ridge matches to 1e-13, XGBoost to
1e-4 (XGBoost itself calculates with 32-bit numbers, so the last digits differ slightly).
"""
import json

import numpy as np
import pandas as pd

from config import RIDGE_FILE, XGB_FILE
from features import build_features

HORIZON_H = 24
MAIN_MODEL = "Ridge"
ALERT_MODEL = "XGBoost"
BASELINE = "Persistence (baseline)"


# ----------------------------------------------------------------------------- Ridge (M2)
def load_ridge():
    if not RIDGE_FILE.exists():
        return None
    return json.loads(RIDGE_FILE.read_text(encoding="utf-8"))


def predict_ridge(card, X):
    x = X[card["features"]].to_numpy(float)
    z = (x - np.array(card["scaler_mean"])) / np.array(card["scaler_scale"])
    return card["intercept"] + z @ np.array(card["coef"])


# ----------------------------------------------------------------------------- XGBoost (M3)
def load_xgboost():
    if not XGB_FILE.exists():
        return None
    learner = json.loads(XGB_FILE.read_text(encoding="utf-8"))["learner"]
    return {
        "base_score": float(learner["learner_model_param"]["base_score"].strip("[]")),
        "features": learner["feature_names"],
        "trees": learner["gradient_booster"]["model"]["trees"],
    }


def predict_xgboost(model, X):
    """Sum of the leaf values of all trees, plus the base score (XGBoost uses 32-bit numbers)."""
    rows = X[model["features"]].to_numpy(dtype=np.float32)
    predictions = []
    for row in rows:
        total = np.float32(0)
        for tree in model["trees"]:
            node = 0
            while tree["left_children"][node] != -1:          # -1 means: this node is a leaf
                value = row[tree["split_indices"][node]]
                if np.isnan(value):
                    go_left = tree["default_left"][node] == 1
                else:
                    go_left = value < np.float32(tree["split_conditions"][node])
                node = tree["left_children"][node] if go_left else tree["right_children"][node]
            total += np.float32(tree["split_conditions"][node])  # a leaf stores its value here
        predictions.append(float(np.float32(model["base_score"]) + total))
    return np.array(predictions)


# ----------------------------------------------------------------------------- forecasts
def all_forecasts(table, rows):
    """Forecasts from every model for the given forecast hours (rows = list of times)."""
    ridge = load_ridge()
    xgb = load_xgboost()
    features = build_features(table).loc[rows]          # both models use the same 29 features
    out = pd.DataFrame(index=pd.DatetimeIndex(rows, name="time"))
    if ridge is not None:
        out[MAIN_MODEL] = predict_ridge(ridge, features)
    if xgb is not None:
        out[ALERT_MODEL] = predict_xgboost(xgb, features)

    # baseline: the highest API of the 24 hours up to and including the forecast hour
    highest_past_24h = table["api"].rolling(24).max()
    highest_past_24h.index = pd.to_datetime(table["time_myt"])
    out[BASELINE] = highest_past_24h.loc[rows].to_numpy()
    return out


def forecast_next_24h(table, as_of=None):
    """Forecasts made at hour `as_of` (default: the last hour in the table)."""
    table = table.sort_values("time_myt").reset_index(drop=True)
    times = pd.to_datetime(table["time_myt"])
    if as_of is None:
        issued_at = times.max()
    else:
        issued_at = pd.Timestamp(as_of)
    table = table[times <= issued_at]               # never use hours after the forecast hour

    forecasts = all_forecasts(table, [issued_at]).iloc[0]
    model_forecasts = forecasts.drop(BASELINE)
    if model_forecasts.isna().any():
        raise ValueError("not enough history: the models need 25 consecutive hours up to the forecast hour")

    # main number: Ridge if its model file is there, otherwise the baseline
    if MAIN_MODEL in forecasts:
        main_name = MAIN_MODEL
    else:
        main_name = BASELINE
    main_value = float(forecasts[main_name])

    # likely range: Ridge forecast + the 10% and 90% points of its test-period errors (actual - forecast)
    ridge = load_ridge()
    interval = None
    if ridge is not None and main_name == MAIN_MODEL:
        low = main_value + ridge["test"]["error_q10"]
        high = main_value + ridge["test"]["error_q90"]
        interval = (low, high)

    return {
        "issued_at": issued_at,
        "window_start": issued_at + pd.Timedelta(hours=1),
        "window_end": issued_at + pd.Timedelta(hours=HORIZON_H),
        "forecasts": forecasts.to_dict(),
        "main": main_value,
        "main_name": main_name,
        "interval": interval,
        "ridge_info": ridge,
    }


def daily_check(table, days=30):
    """For each recent day: forecasts made at 23:00 the evening before vs the day's highest API.

    Nothing is stored: because every forecast uses only data up to 23:00 of the previous day,
    it can be recomputed at any time from the downloaded history.
    """
    table = table.sort_values("time_myt").reset_index(drop=True)
    times = pd.to_datetime(table["time_myt"])
    api = table["api"].copy()
    api.index = times

    # every 23:00 that has 25 hours of history before it and the full next day after it
    issue_times = []
    actual_values = []
    for issued in times[table["hour_myt"] == 23]:
        history = api[api.index <= issued]
        next_day = api[(api.index > issued) & (api.index <= issued + pd.Timedelta(hours=24))]
        if len(history) >= 25 and len(next_day) == 24:
            issue_times.append(issued)
            actual_values.append(next_day.max())
    issue_times = issue_times[-days:]
    actual_values = actual_values[-days:]
    if len(issue_times) == 0:
        return pd.DataFrame()

    forecasts = all_forecasts(table, issue_times)
    result = pd.DataFrame()
    result["date"] = [(issued + pd.Timedelta(hours=1)).date() for issued in issue_times]
    result["actual"] = actual_values
    for column in forecasts.columns:
        result[column] = forecasts[column].to_numpy()
    return result.dropna()
