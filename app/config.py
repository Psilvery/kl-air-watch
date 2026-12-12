"""
Shared settings for KL Air Watch.

DATA CONTRACT (agree with M1 / M3):
- When M1's merged modelling table is ready, keep these column names, or change only
  the mapping below. The pages read columns through these constants, never by raw name.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Current source: GA1 cleaned hourly file (air quality + constructed API, MYT)
HOURLY_FILE = DATA_DIR / "hourly_complete_myt_days.csv"
# Future source from M1 (air + weather merged). Leave None until it exists.
WEATHER_FILE = None  # e.g. DATA_DIR / "hourly_model_table.csv"

# Model results from M2 / M3 (see data/model_results/README.md for the format)
RESULTS_DIR = DATA_DIR / "model_results"
MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_FILE = RESULTS_DIR / "feature_importance.csv"
N_TEST_DAYS_BASELINE = 28  # test window used for the placeholder baseline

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

# DOE Malaysia API categories: (upper bound inclusive, label, colour, advice)
CATEGORIES = [
    (50, "Good", "#2e8b57",
     "Air quality is good. Normal outdoor activities."),
    (100, "Moderate", "#d4a017",
     "Acceptable. Unusually sensitive people should watch for symptoms."),
    (200, "Unhealthy", "#e8710a",
     "Children, the elderly and people with asthma or heart disease should limit "
     "prolonged outdoor exertion."),
    (300, "Very Unhealthy", "#c62828",
     "Everyone should reduce outdoor activity. Sensitive groups should stay indoors; "
     "schools should move PE and outdoor events indoors."),
    (float("inf"), "Hazardous", "#6a1b9a",
     "Avoid all outdoor activity and follow official DOE / MOH instructions."),
]

POLLUTANT_LABEL = {"pm25": "PM2.5", "pm10": "PM10", "o3": "Ozone (O₃)", "no2": "NO₂",
                   "so2": "SO₂", "co": "CO"}

# Chart style (shared with the PPT template)
STYLE = {
    "primary": "#257de0",   # forecast / main series
    "actual": "#191919",    # observed values
    "secondary": "#f47230", # comparison series
    "grid": "#e6e6e6",
    "muted": "#666666",
    "font": "DejaVu Sans",
}


def category_of(api: float):
    """Return (label, colour, advice) for an API value."""
    for upper, label, colour, advice in CATEGORIES:
        if api <= upper:
            return label, colour, advice
    return CATEGORIES[-1][1:]
