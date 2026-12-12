"""
Prediction interface for KL Air Watch.

PLACEHOLDER: until M3 freezes the final model, the forecast is the naive baseline
"tomorrow's hour h = today's hour h". Replace only the body of `predict_next_day`;
the pages depend on its inputs and outputs, not on how it predicts.

INTERFACE (agree with M3)
-------------------------
input : hourly DataFrame with at least columns `time`, `date`, `hour`, `api`
        (plus any feature columns the final model needs, from M1's table)
output: dict with
        date        -> pd.Timestamp of the forecast day
        api_max     -> float, forecast daily maximum API
        hourly      -> DataFrame[hour, api_forecast] (24 rows) or None if the
                       final model only predicts the daily maximum
        model_name  -> str shown in the app
        is_placeholder -> bool (True shows a banner in the app)
"""
import pandas as pd

MODEL_NAME = "Naive baseline (placeholder)"
IS_PLACEHOLDER = True


def predict_next_day(hourly: pd.DataFrame, as_of_date=None) -> dict:
    """Forecast the day after `as_of_date` (default: last day in the data),
    using only data up to and including `as_of_date`."""
    hourly = hourly.sort_values("time")
    last = hourly["date"].max() if as_of_date is None else pd.Timestamp(as_of_date)
    past = hourly[hourly["date"] <= last]
    today = past[past["date"] == last][["hour", "api"]]

    # ---- replace from here with M3's final model ----
    fc = today.rename(columns={"api": "api_forecast"}).reset_index(drop=True)
    # ---- to here ----

    return {
        "date": last + pd.Timedelta(days=1),
        "api_max": float(fc["api_forecast"].max()),
        "hourly": fc,
        "model_name": MODEL_NAME,
        "is_placeholder": IS_PLACEHOLDER,
    }
