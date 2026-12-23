"""
Read the model results handed over by the modelling team (M2 / M3).

Files live in data/model_results/ (format and provenance: data/model_results/README.md).
Every reader returns None when its file is missing, so a page can show a notice instead.
"""
import pandas as pd

from config import (BASELINE_COLOR, COEFFICIENTS_FILE, FEATURE_IMPORTANCE_FILE, HIGH_API_FILE,
                    HIGH_API_THRESHOLD, MODEL_COLORS, MODEL_COMPARISON_FILE, MODEL_SELECTION_FILE,
                    OTHER_MODEL_COLOR, TEST_PREDICTIONS_FILE)

_CANON = {"model": "Model", "mae": "MAE", "rmse": "RMSE", "r2": "R2"}


def _read(path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def is_baseline(name) -> bool:
    n = str(name).lower()
    return "persistence" in n or "baseline" in n


def load_comparison():
    """Test-period scores, one row per model: Model, MAE, RMSE, R2 (+ optional extra columns)."""
    df = _read(MODEL_COMPARISON_FILE)
    if df is None:
        return None
    new_names = {}
    for column in df.columns:
        if column.lower() in _CANON:
            new_names[column] = _CANON[column.lower()]
    return df.rename(columns=new_names)


def load_test_predictions():
    """time = forecast hour t; actual = highest API in t+1..t+24; other columns = model forecasts."""
    df = _read(TEST_PREDICTIONS_FILE)
    if df is None:
        return None
    # all times are Malaysia times; any "T" or "Z" in the text is removed first, so "2026-10-17T09:00:00Z"
    # and "2026-10-17 09:00:00" are read as the same Malaysia time
    df["time"] = pd.to_datetime(df["time"].astype(str).str.replace("Z", "").str.replace("T", " "))
    return df.sort_values("time").reset_index(drop=True)


def model_columns(test_predictions) -> list:
    """The model names in the test-prediction table (every column except time and actual)."""
    names = []
    for column in test_predictions.columns:
        if column not in ("time", "actual"):
            names.append(column)
    return names


def load_high_api():
    return _read(HIGH_API_FILE)


def load_coefficients():
    """feature + signed standardised coefficient (second column, whatever its name)."""
    df = _read(COEFFICIENTS_FILE)
    if df is None:
        return None
    return df.rename(columns={df.columns[0]: "feature", df.columns[1]: "coefficient"})


def load_feature_importance():
    """M3: feature, rf_importance (Random Forest, normalised), xgb_gain (XGBoost)."""
    return _read(FEATURE_IMPORTANCE_FILE)


def load_model_selection():
    """M3: CV RMSE on the training period (used to choose the model) next to the test scores."""
    return _read(MODEL_SELECTION_FILE)


def model_colours(comparison, test_predictions) -> dict:
    """One fixed colour per model name (config.MODEL_COLORS); the baseline is always grey.
    Colour follows the model, never its position in a file or a chart."""
    names = []
    if comparison is not None:
        names.extend(comparison["Model"])
    if test_predictions is not None:
        for name in model_columns(test_predictions):
            if name not in names:
                names.append(name)
    colours = {}
    for name in names:
        if is_baseline(name):
            colours[name] = BASELINE_COLOR
        elif name in MODEL_COLORS:
            colours[name] = MODEL_COLORS[name]
        else:
            colours[name] = OTHER_MODEL_COLOR
    return colours


def high_api_episodes(test_predictions, threshold=HIGH_API_THRESHOLD) -> list:
    """Runs of consecutive forecast hours whose actual next-24h maximum exceeds the threshold."""
    is_high = test_predictions["actual"] > threshold
    runs = []
    start = None          # first hour of the current run
    previous = None       # last high hour seen so far
    for time, high in zip(test_predictions["time"], is_high):
        if high:
            if start is None:
                start = time
            previous = time
        elif start is not None:
            runs.append((start, previous))
            start = None
    if start is not None:
        runs.append((start, previous))
    return runs
