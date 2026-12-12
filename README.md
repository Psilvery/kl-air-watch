# KL Air Watch — WQD7001 GA2 data product (Group 7)

Streamlit web app that shows the Air Pollutant Index (API) outlook for central Kuala Lumpur
(Open-Meteo CAMS grid cell 3.10°N, 101.70°E).

**Status:** interface complete with GA1 air-quality data. The forecast is a placeholder
(naive baseline: tomorrow = today) until the final model from the modelling team is connected.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Structure
```
product/
├── app/
│   ├── app.py          # pages and charts
│   ├── config.py       # data paths, column mapping, DOE categories, colours
│   ├── data_loader.py  # load hourly data, build daily summary
│   └── predictor.py    # forecast interface (placeholder; swap in the final model here)
├── data/hourly_complete_myt_days.csv   # GA1 cleaned hourly data (MYT)
├── .streamlit/config.toml              # theme
├── docs/                               # team notes
└── requirements.txt
```

## Pages
1. Tomorrow's outlook — forecast max API, DOE category, peak hour, health advice, hourly curve
2. Recent air quality — daily max/mean, days per category, worst days
3. Daily pattern — average hourly API, cleanest and riskiest hours, dominant pollutant
4. Back-test a day — forecast vs actual for any past day (uses only earlier data)
5. Weather — placeholder until the merged air + weather table is ready
6. Health guide & data — DOE categories, advice, data source and limitations

## Deploy (Streamlit Community Cloud)
Push this folder to a public GitHub repository → https://share.streamlit.io → New app →
select the repository, branch `main`, main file `app/app.py` → Deploy.

## Data
Open-Meteo Air Quality API (CAMS), CC BY 4.0. API reconstructed with DOE APIMS sub-index formulas;
an API-like index, not official DOE readings.
