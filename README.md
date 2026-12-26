# KL Air Watch — WQD7001 GA2 data product (Group 7)

Streamlit web app for the Air Pollutant Index (API) in central Kuala Lumpur
(Open-Meteo CAMS grid cell 3.10°N, 101.70°E).

- **Study data:** the team dataset `hourly_api_weather_v2.csv` (air quality + constructed API + weather,
  2,280 hours, 3 Aug – 5 Nov 2026 MYT). Pages 2–6 use it.
- **Live data:** when the app is opened, the first page downloads the last 31 days from the same two
  Open-Meteo services (at most once an hour) and rebuilds the API with the same DOE formulas. Nobody has
  to run a script for the forecast to stay up to date.
- **Forecast target (team definition):** at each hour t, the highest API in the next 24 hours (t+1 … t+24).
- **Models:** Ridge regression (M2) is the main model because it had the lowest error in training-period
  cross-validation. XGBoost (M3) is the high-pollution alert model. In 76 test hours the next 24 hours went
  above API 200; XGBoost caught 19 of them with 2 false alerts, and Ridge caught 1. The persistence baseline
  (highest API in the past 24 hours) is shown for comparison. Both model files are JSON. They were checked
  against the modelling team's 447 test predictions (max difference 5.7e-14 for Ridge and 1.1e-04 for XGBoost).

## Run locally
Python 3.11 or newer.
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
Forecast from the latest data in the terminal (same code as page 1):
```bash
python tools/forecast_tomorrow.py          # add --save to keep the tables in forecast_log/
```

## Structure
```
04_Data_Product/
├── app/
│   ├── app.py          # the 6 pages: one function per part of a page, called in screen order at the end
│   ├── config.py       # paths, live-data settings, DOE categories, labels, colours
│   ├── data_loader.py  # load hourly data, daily summary
│   ├── live_data.py    # download the latest Open-Meteo data and build the same hourly table
│   ├── api_calc.py     # DOE APIMS sub-indices and API (same formulas as M1's build_dataset.py)
│   ├── features.py     # the 29 model features (same as the M2 notebook)
│   ├── predictor.py    # Ridge, XGBoost and persistence forecasts; day-by-day check of past forecasts
│   └── results.py      # read test-period results from data/model_results/
├── data/
│   ├── hourly_api_weather_v2.csv     # team dataset (copy of 01_Data_Preprocessing output, unchanged)
│   ├── figures/                      # three figures from the team's EDA, shown unchanged on pages 2 and 4
│   └── model_results/                # test-period results from the modelling team (see its README)
├── models/
│   ├── M2_ridge_v2.json              # Ridge: coefficients, scaling, test scores
│   └── M3_xgb_final.json             # XGBoost: M3's own model file (100 trees)
├── tools/
│   ├── export_ridge_model.py         # rebuilds the Ridge file from the data and checks it against M2
│   └── forecast_tomorrow.py          # command-line version of page 1
├── .streamlit/config.toml            # theme
└── requirements.txt
```

## Pages
1. Next 24 hours (live data): the latest hour (API, main pollutant, temperature, humidity, wind), then the
   highest API expected (Ridge), DOE category, likely range (with how often it held the actual value in
   the last 7 days) and health advice. All three models are marked
   on a DOE colour scale and listed in a table. A warning appears when Ridge or XGBoost is above API 200,
   and a reminder when XGBoost and persistence are both in a higher category than Ridge. Below, the
   forecasts made at 23:00 each evening are compared with the next day's actual highest API, with each
   model's average error. Days from the training period are left out.
2. Air quality, Aug–Nov (the study period): how many of the 95 days reached Unhealthy or above (82),
   the worst day, daily max and mean, days per category; a typical day
   (mean API lowest at 07:00 and highest at 18:00, 64% of daily peaks between 15:00 and 19:00); which pollutant sets
   the typical level (PM2.5) and the daily peak (ozone)
3. Back-test: pick a day and an hour in the held-out test period and replay that forecast against
   what happened in the next 24 hours (all 5 models)
4. Weather: ozone by temperature, and Pearson r between daily weather, pollutants and the daily max API
5. Model performance: CV and test scores of all models and how the main model was chosen, forecast vs actual,
   high-pollution check (hits / 76, false alerts, high-API MAE); Ridge coefficients and
   Random Forest / XGBoost feature importance in a section that opens on click
6. Health guide & data: DOE categories and advice, data sources, which model to use for what
   (Ridge for the general trend, XGBoost for alerts), limitations

The colours follow the team's EDA slides (navy, blue-grey cards). The DOE categories use the official
APIMS colours (blue, green, yellow, orange, red), always together with the category name.

## Figures from the team's EDA
| File in `data/figures/` | Source |
|---|---|
| `01_daily_api_max_mean.png` | GA1 EDA of the same 2,280 hours |
| `fig07_temperature_quintiles.png`, `fig05_daily_correlation.png` | GA2 EDA, `02_EDA/outputs/figures/` |

## Rebuild the Ridge model file
```bash
pip install scikit-learn
python tools/export_ridge_model.py
```
The script stops with an error if the exported model does not reproduce M2's test predictions.
The XGBoost file is M3's `xgb_final.json`, copied unchanged.

## Deploy (Streamlit Community Cloud)
Push this folder to a public GitHub repository → https://share.streamlit.io → Create app →
select the repository, branch `main`, main file `app/app.py` → Deploy.

## Data and limitations
Open-Meteo Air Quality API (CAMS) and Open-Meteo weather data, CC BY 4.0. The API is reconstructed with
the DOE APIMS sub-index formulas: an API-like index from modelled concentrations, not official DOE readings.
The models are not retrained on live data. In December 2026 the air was much cleaner than in
August–November: over 14–20 December both models forecast about 47–49 API points too high on average,
while persistence was off by about 6. The app shows this record on page 1 and warns users when it happens.
