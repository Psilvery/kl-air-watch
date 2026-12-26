"""
The three forecasts of the app. Target: at hour t, the HIGHEST API in the next 24 hours (t+1 ... t+24).

  Ridge        the main model (M2): lowest cross-validation error
  XGBoost      the alert model (M3): caught the most high-pollution hours
  Persistence  the baseline: the highest API in the past 24 hours

Both model files are plain JSON, so the app does not need scikit-learn or xgboost:
  models/M2_ridge_v2.json    forecast = intercept + sum of coefficient * (value - mean) / scale
  models/M3_xgb_final.json   XGBoost's own file: 100 small trees whose results are added up
They give the modelling team's 447 test predictions again (largest difference: Ridge 6e-14, XGBoost 1e-4).
"""
import json

import numpy as np
import pandas as pd

from config import RIDGE_FILE, XGB_FILE
from features import build_features

MAIN_MODEL = "Ridge"
ALERT_MODEL = "XGBoost"
BASELINE = "Persistence (baseline)"


def load_ridge():
    return json.loads(RIDGE_FILE.read_text(encoding="utf-8"))


def predict_ridge(ridge, features):
    values = features[ridge["features"]].to_numpy(float)
    standardised = (values - np.array(ridge["scaler_mean"])) / np.array(ridge["scaler_scale"])
    return ridge["intercept"] + standardised @ np.array(ridge["coef"])


def load_xgboost():
    learner = json.loads(XGB_FILE.read_text(encoding="utf-8"))["learner"]
    return {
        "base_score": float(learner["learner_model_param"]["base_score"].strip("[]")),
        "features": learner["feature_names"],
        "trees": learner["gradient_booster"]["model"]["trees"],
    }


def tree_result(tree, row):
    node = 0
    while tree["left_children"][node] != -1:            # -1 means: this node is a leaf
        value = row[tree["split_indices"][node]]
        limit = np.float32(tree["split_conditions"][node])
        if value < limit:
            node = tree["left_children"][node]
        else:
            node = tree["right_children"][node]
    return np.float32(tree["split_conditions"][node])   # a leaf keeps its value here


def predict_xgboost(xgb, features):
    rows = features[xgb["features"]].to_numpy(dtype=np.float32)
    predictions = []
    for row in rows:
        total = np.float32(0)
        for tree in xgb["trees"]:
            total += tree_result(tree, row)
        predictions.append(float(np.float32(xgb["base_score"]) + total))
    return np.array(predictions)


def all_forecasts(table, forecast_hours):
    features = build_features(table).loc[forecast_hours]        # both models use the same 29 features
    highest_past_24h = table["api"].rolling(24).max()
    highest_past_24h.index = pd.to_datetime(table["time_myt"])
    return pd.DataFrame({
        MAIN_MODEL: predict_ridge(load_ridge(), features),
        ALERT_MODEL: predict_xgboost(load_xgboost(), features),
        BASELINE: highest_past_24h.loc[forecast_hours].to_numpy(),
    }, index=forecast_hours)


def sort_by_time(table):
    table = table.copy()
    table["time_myt"] = pd.to_datetime(table["time_myt"])
    return table.sort_values("time_myt").reset_index(drop=True)


def likely_range(ridge_forecast):
    """Ridge forecast + the 10% and 90% points of its test-period errors (actual - forecast)."""
    test_errors = load_ridge()["test"]
    low = np.maximum(ridge_forecast + test_errors["error_q10"], 0)
    return low, ridge_forecast + test_errors["error_q90"]


def forecast_next_24h(table):
    table = sort_by_time(table)
    issued_at = table["time_myt"].iloc[-1]
    forecasts = all_forecasts(table, [issued_at]).iloc[0]
    if forecasts.isna().any():
        raise ValueError("not enough history: the models need 25 consecutive hours up to the forecast hour")

    main = float(forecasts[MAIN_MODEL])
    low, high = likely_range(main)
    return {
        "issued_at": issued_at,
        "window_start": issued_at + pd.Timedelta(hours=1),
        "window_end": issued_at + pd.Timedelta(hours=24),
        "forecasts": forecasts.to_dict(),
        "main": main,
        "likely_low": low,
        "likely_high": high,
    }


def daily_check(table, days=30):
    """For each recent day: the forecasts made at 23:00 the evening before, and the day's actual highest API.

    Nothing is saved. A forecast only uses data up to its own hour, so it can be calculated again at any time.
    Hours before the test period are left out, because the models were trained on them.
    """
    table = sort_by_time(table)
    api = table.set_index("time_myt")["api"]
    test_start = pd.Timestamp(load_ridge()["test"]["first_forecast_hour"])

    forecast_hours = []
    actual_values = []
    for time in api.index[(api.index.hour == 23) & (api.index >= test_start)]:
        history = api[api.index <= time]
        next_day = api[(api.index > time) & (api.index <= time + pd.Timedelta(hours=24))]
        if len(history) >= 25 and len(next_day) == 24:      # enough history, and the next day is complete
            forecast_hours.append(time)
            actual_values.append(next_day.max())
    forecast_hours = forecast_hours[-days:]
    actual_values = actual_values[-days:]
    if len(forecast_hours) == 0:
        return pd.DataFrame()

    check = all_forecasts(table, forecast_hours)
    check.insert(0, "actual", actual_values)
    low, high = likely_range(check[MAIN_MODEL])
    check["in_range"] = check["actual"].between(low, high)
    check.insert(0, "date", [(time + pd.Timedelta(hours=1)).date() for time in forecast_hours])
    return check.dropna().reset_index(drop=True)
