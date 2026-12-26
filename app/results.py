"""Read the test-period results of the modelling team (M2, M3) from data/model_results/."""
import pandas as pd

from config import (COEFFICIENTS_FILE, COMPARISON_FILE, HIGH_API_FILE, IMPORTANCE_FILE, SELECTION_FILE,
                    TEST_PREDICTIONS_FILE)


def load_comparison():
    return pd.read_csv(COMPARISON_FILE)


def load_test_predictions():
    table = pd.read_csv(TEST_PREDICTIONS_FILE)
    # remove T and Z: all times are Malaysia times
    text = table["time"].astype(str).str.replace("T", " ").str.replace("Z", "")
    table["time"] = pd.to_datetime(text)
    return table


def load_high_api():
    return pd.read_csv(HIGH_API_FILE)


def load_coefficients():
    table = pd.read_csv(COEFFICIENTS_FILE)
    table.columns = ["feature", "coefficient"]
    return table


def load_feature_importance():
    return pd.read_csv(IMPORTANCE_FILE)


def load_model_selection():
    return pd.read_csv(SELECTION_FILE)
