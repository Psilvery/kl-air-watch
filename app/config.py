"""
Shared settings for KL Air Watch.

DATA CONTRACT: the app reads the team dataset 01_Data_Preprocessing/hourly_api_weather_v2.csv
(copied unchanged into data/). Pages read columns through the constants below, never by raw name.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Team dataset (M1, v2): 2,280 hours, air quality + constructed API + weather, Malaysia time
HOURLY_FILE = DATA_DIR / "hourly_api_weather_v2.csv"
# Example input for the upload feature: last 48 hours of HOURLY_FILE, model columns only
SAMPLE_INPUT_FILE = DATA_DIR / "sample_input_last48h.csv"

# Forecast models (both plain JSON, see app/predictor.py). If a file is missing, that model is skipped;
# with no model at all, page 1 falls back to the persistence baseline.
RIDGE_FILE = ROOT / "models" / "M2_ridge_v2.json"     # M2, written by tools/export_ridge_model.py
XGB_FILE = ROOT / "models" / "M3_xgb_final.json"      # M3, xgb_final.json saved by M3's R script

# Live data (page 1): downloaded from Open-Meteo each time the app is opened, kept for 1 hour
LIVE_LATITUDE, LIVE_LONGITUDE = 3.10, 101.70           # same point as the study data
LIVE_PAST_DAYS = 31                                    # history to download (max 92)
LIVE_REFRESH_SECONDS = 3600

# Model results from M2 / M3 (format and provenance: data/model_results/README.md).
# Team target: at hour t, the HIGHEST API in the next 24 hours (t+1 ... t+24).
RESULTS_DIR = DATA_DIR / "model_results"
MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"      # Model, MAE, RMSE, R2
TEST_PREDICTIONS_FILE = RESULTS_DIR / "test_predictions.csv"      # time, actual, one column per model
HIGH_API_FILE = RESULTS_DIR / "high_api_check.csv"                # API > 200 diagnostic
COEFFICIENTS_FILE = RESULTS_DIR / "ridge_coefficients.csv"        # standardised Ridge coefficients
FEATURE_IMPORTANCE_FILE = RESULTS_DIR / "feature_importance.csv"  # M3: rf_importance, xgb_gain
MODEL_SELECTION_FILE = RESULTS_DIR / "model_selection.csv"        # M3: CV RMSE ranking + test scores
DEFAULT_MODEL = "Ridge"  # main model: lowest training-period CV RMSE (M2, confirmed by M3's comparison)
HIGH_API_THRESHOLD = 200

# Column mapping (logical name -> column in the CSV)
COL = {
    "time": "time_myt",     # local time, Asia/Kuala_Lumpur
    "api": "api",           # constructed hourly API
    "dominant": "dominant", # pollutant sub-index that sets the API
    "pm25": "pm25",
    "o3": "o3",
    "no2": "no2",
    "uvi": "uvi",
}

SITE_NAME = "Central Kuala Lumpur (3.10°N, 101.70°E)"
WEATHER_SITE = "neighbouring Open-Meteo weather grid cell (3.13°N, 101.69°E, about 3.5 km away)"

# Weather variables shown on the Weather page: column -> (label, unit, daily aggregation)
WEATHER_VARS = {
    "temp": ("Temperature", "°C", "mean"),
    "rh": ("Relative humidity", "%", "mean"),
    "cloud": ("Cloud cover", "%", "mean"),
    "wind": ("Wind speed", "km/h", "mean"),
    "precip": ("Rainfall", "mm", "sum"),
    "vis": ("Visibility", "m", "mean"),
    "pressure": ("Air pressure (sea level)", "hPa", "mean"),
}
OUTCOMES = {"api": ("API", ""), "o3": ("Ozone", "µg/m³"), "pm25": ("PM2.5", "µg/m³")}

# DOE Malaysia API categories: (upper bound inclusive, label, colour, advice).
# The colours follow the DOE APIMS scheme: blue, green, yellow, orange, red.
CATEGORIES = [
    (50, "Good", "#2F7FC1",
     "Air quality is good. Normal outdoor activities."),
    (100, "Moderate", "#2E9E4F",
     "Acceptable. Unusually sensitive people should watch for symptoms."),
    (200, "Unhealthy", "#E6C200",
     "Children, the elderly and people with asthma or heart disease should limit "
     "prolonged outdoor exertion."),
    (300, "Very Unhealthy", "#E8650F",
     "Everyone should reduce outdoor activity. Sensitive groups should stay indoors; "
     "schools should move PE and outdoor events indoors."),
    (float("inf"), "Hazardous", "#B3261E",
     "Avoid all outdoor activity and follow official DOE / MOH instructions."),
]
UNHEALTHY_FROM = 100   # a daily maximum above 100 = Unhealthy or worse

POLLUTANT_LABEL = {"pm25": "PM2.5", "pm10": "PM10", "o3": "Ozone (O₃)", "no2": "NO₂",
                   "so2": "SO₂", "co": "CO"}

# Plain-language names for the 29 model features (M2/M3 feature set)
FEATURE_LABELS = {
    "api": "API now", "pm25": "PM2.5 now", "pm10": "PM10 now", "o3": "Ozone now",
    "no2": "NO₂ now", "so2": "SO₂ now", "co": "CO now", "aod": "Aerosol optical depth now",
    "temp": "Temperature now", "rh": "Relative humidity now", "wind": "Wind speed now",
    "pressure": "Air pressure now", "cloud": "Cloud cover now", "vis": "Visibility now",
    "api_lag1": "API 1 h ago", "api_lag3": "API 3 h ago", "api_lag6": "API 6 h ago",
    "api_lag12": "API 12 h ago", "api_lag24": "API 24 h ago",
    "api_max24": "Highest API, past 24 h", "api_mean24": "Average API, past 24 h",
    "api_mean6": "Average API, past 6 h", "o3_max24": "Highest ozone, past 24 h",
    "pm25_max24": "Highest PM2.5, past 24 h", "precip6": "Rainfall, past 6 h",
    "precip24": "Rainfall, past 24 h", "hr_sin": "Hour of day (sine)",
    "hr_cos": "Hour of day (cosine)", "is_weekend": "Weekend",
}

# Colours: the style of M4's EDA slides (navy titles and data, light blue-grey cards, steel blue, orange accent)
NAVY = "#0F4662"           # titles, headings, observed API, single-series charts
STEEL = "#5C8AA6"          # second series in a chart (for example the weather line)
TEXT = "#17313E"           # body text, the same as textColor in .streamlit/config.toml
TEXT_MUTED = "#5C7A88"     # page messages and axis ticks (M4's subtitle colour)
NOTE_TEXT = "#4A6672"      # small text on light cards
CARD_LIGHT = "#DBE5EA"     # card backgrounds, as on M4's slides
CARD_MID = "#A9BECB"
LIGHT_LINE = "#A9BECB"     # context lines: daily mean, API before a forecast
THRESHOLD_COLOR = "#C0504D"  # dashed line at API 200, as in M4's charts

STYLE = {
    "actual": NAVY,         # observed values
    "primary": NAVY,        # single-series charts and shading
    "secondary": STEEL,
    "grid": "#E3E9ED",
    "edge": "#B8C7D0",
    "muted": TEXT_MUTED,
    "font": "DejaVu Sans",
}
# One fixed colour per model name, so a model keeps its colour on every page.
# Ridge (main model) is steel blue, XGBoost (alert model) is orange as in M3's figures.
# Checked with the dataviz palette validator (colour-blind separation, contrast) in this order.
MODEL_COLORS = {
    "OLS": "#C24C86",
    "Ridge": "#3A80B8",
    "Lasso": "#A88A12",
    "Random Forest": "#16A085",
    "XGBoost": "#D9782F",
}
OTHER_MODEL_COLOR = "#6E6E9E"   # a model name not in the list above
BASELINE_COLOR = "#97A6AE"      # persistence baseline, always drawn dashed or dotted
# Diverging pair for signed effects (pushes the forecast up / down)
EFFECT_UP = "#C0504D"
EFFECT_DOWN = "#2F6F9F"


def category_of(api: float):
    """Return (label, colour, advice) for an API value."""
    for upper, label, colour, advice in CATEGORIES:
        if api <= upper:
            return label, colour, advice
    return CATEGORIES[-1][1:]
