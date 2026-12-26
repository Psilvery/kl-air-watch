"""
Settings used by the whole app: files, live data, DOE categories, labels and colours.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the 04_Data_Product folder
DATA_DIR = ROOT / "data"
RESULTS_DIR = DATA_DIR / "model_results"

# Study data (M1): 2,280 hours of air quality, API and weather in Malaysia time,
# an unchanged copy of 01_Data_Preprocessing/hourly_api_weather_v2.csv
HOURLY_FILE = DATA_DIR / "hourly_api_weather_v2.csv"

# Forecast models, saved as plain JSON (see predictor.py)
RIDGE_FILE = ROOT / "models" / "M2_ridge_v2.json"     # M2, written by tools/export_ridge_model.py
XGB_FILE = ROOT / "models" / "M3_xgb_final.json"      # M3, xgb_final.json saved by M3's R script

# Test-period results from M2 and M3 (sources and columns: data/model_results/README.md)
COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"        # MAE, RMSE and R2 of every model
TEST_PREDICTIONS_FILE = RESULTS_DIR / "test_predictions.csv"  # actual value and every forecast, hour by hour
HIGH_API_FILE = RESULTS_DIR / "high_api_check.csv"            # hits and false alerts above API 200
COEFFICIENTS_FILE = RESULTS_DIR / "ridge_coefficients.csv"    # standardised Ridge coefficients
IMPORTANCE_FILE = RESULTS_DIR / "feature_importance.csv"      # Random Forest and XGBoost
SELECTION_FILE = RESULTS_DIR / "model_selection.csv"          # cross-validation ranking

# Figures from the team's EDA, unchanged (sources: README.md)
FIGURES_DIR = DATA_DIR / "figures"
DAILY_API_FIGURE = FIGURES_DIR / "01_daily_api_max_mean.png"
TEMPERATURE_FIGURE = FIGURES_DIR / "fig07_temperature_quintiles.png"
DAILY_CORRELATION_FIGURE = FIGURES_DIR / "fig05_daily_correlation.png"

# app.py checks that all these files are there before it starts
REQUIRED_FILES = [HOURLY_FILE, RIDGE_FILE, XGB_FILE, COMPARISON_FILE, TEST_PREDICTIONS_FILE, HIGH_API_FILE,
                  COEFFICIENTS_FILE, IMPORTANCE_FILE, SELECTION_FILE, DAILY_API_FIGURE, TEMPERATURE_FIGURE,
                  DAILY_CORRELATION_FIGURE]

# Live data (page 1): downloaded from Open-Meteo when the app is opened, kept for one hour
LIVE_LATITUDE = 3.10            # the same point as the study data
LIVE_LONGITUDE = 101.70
LIVE_PAST_DAYS = 31             # days of history to download
LIVE_REFRESH_SECONDS = 3600

SITE_NAME = "Central Kuala Lumpur (3.10°N, 101.70°E)"
WEATHER_SITE = "neighbouring Open-Meteo weather grid cell (3.13°N, 101.69°E, about 3.5 km away)"

# DOE Malaysia API categories: (upper limit, name, colour, advice).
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
UNHEALTHY_FROM = 100        # a day whose highest API is above 100 is Unhealthy or worse
HIGH_API_THRESHOLD = 200    # above 200 = Very Unhealthy: the level of the red warning

POLLUTANT_LABEL = {"pm25": "PM2.5", "pm10": "PM10", "o3": "Ozone (O₃)", "no2": "NO₂",
                   "so2": "SO₂", "co": "CO"}

# Plain names for the 29 model features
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

# Colours in the style of M4's slides
NAVY = "#0F4662"             # titles, big numbers, actual values
TEXT = "#17313E"             # body text (the same as textColor in .streamlit/config.toml)
TEXT_MUTED = "#5C7A88"       # page messages and chart axes
NOTE_TEXT = "#4A6672"        # small text on light cards
CARD_LIGHT = "#DBE5EA"       # card backgrounds
CARD_MID = "#A9BECB"
LIGHT_LINE = "#A9BECB"       # line in the background: API before a forecast
GRID_COLOR = "#E3E9ED"
EDGE_COLOR = "#B8C7D0"
THRESHOLD_COLOR = "#C0504D"  # dashed line at API 200
EFFECT_UP = "#C0504D"        # Ridge coefficients that push the forecast up ...
EFFECT_DOWN = "#2F6F9F"      # ... or down

# One fixed colour per model, the same on every page (chosen so that colour-blind readers can tell them apart)
MODEL_COLORS = {
    "OLS": "#C24C86",
    "Ridge": "#3A80B8",
    "Lasso": "#A88A12",
    "Random Forest": "#16A085",
    "XGBoost": "#D9782F",
    "Persistence (baseline)": "#97A6AE",
}


def category_of(api):
    for upper, name, colour, advice in CATEGORIES:
        if api <= upper:
            return name, colour, advice
