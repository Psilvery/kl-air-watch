"""
Download the latest hourly data from Open-Meteo and build the same table as hourly_api_weather_v2.csv.

The app calls get_latest() when it is opened and keeps the result for one hour, so the forecast stays
up to date without anyone running a script.
The sources match the study data: air quality from the Air Quality API (CAMS) and weather from the
Forecast API (the live version of the Historical Forecast data used for training), both at 3.10°N, 101.70°E.
"""
import pandas as pd
import requests

from api_calc import add_api
from config import LIVE_LATITUDE, LIVE_LONGITUDE, LIVE_PAST_DAYS

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# Open-Meteo variable name -> column name used in our dataset
AIR_VARIABLES = {"pm2_5": "pm25", "pm10": "pm10", "ozone": "o3", "nitrogen_dioxide": "no2",
                 "sulphur_dioxide": "so2", "carbon_monoxide": "co", "aerosol_optical_depth": "aod"}
WEATHER_VARIABLES = {"temperature_2m": "temp", "relative_humidity_2m": "rh", "precipitation": "precip",
                     "cloud_cover": "cloud", "pressure_msl": "pressure", "wind_speed_10m": "wind",
                     "visibility": "vis"}


def download(url, variables):
    params = {
        "latitude": LIVE_LATITUDE,
        "longitude": LIVE_LONGITUDE,
        "hourly": ",".join(variables),
        "past_days": LIVE_PAST_DAYS,
        "forecast_days": 1,             # also the hours of today
        "timezone": "GMT",
    }
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()         # an error answer from the server stops here
    return response.json()


def to_table(data, variables):
    table = pd.DataFrame(data["hourly"]).rename(columns=variables).rename(columns={"time": "time_utc"})
    table["time_utc"] = pd.to_datetime(table["time_utc"])
    return table


def build_table(air_json, weather_json, now_utc):
    air = to_table(air_json, AIR_VARIABLES)
    weather = to_table(weather_json, WEATHER_VARIABLES)
    table = air.merge(weather, on="time_utc")
    table = table[table["time_utc"] <= now_utc]            # Open-Meteo also sends forecasts for later hours
    table = table.sort_values("time_utc").reset_index(drop=True)

    # fill gaps of up to 3 hours inside the data, the same rule M1 used for the study data
    value_cols = list(AIR_VARIABLES.values()) + list(WEATHER_VARIABLES.values())
    filled = table.set_index("time_utc")[value_cols].interpolate(method="time", limit=3, limit_area="inside")
    table[value_cols] = filled.to_numpy()

    # stop at the last hour where every value is available (the newest hours can still be missing)
    complete = table[value_cols].notna().all(axis=1)
    last_complete_row = complete[complete].index.max()
    table = table.loc[:last_complete_row]

    table = add_api(table)
    table["time_myt"] = table["time_utc"] + pd.Timedelta(hours=8)
    table["hour_myt"] = table["time_myt"].dt.hour

    # the first 24 hours are only used to compute the 24-hour averages of PM2.5 and PM10
    start = table["time_utc"].min() + pd.Timedelta(hours=24)
    return table[table["time_utc"] >= start].reset_index(drop=True)


def get_latest():
    air = download(AIR_URL, AIR_VARIABLES)
    weather = download(WEATHER_URL, WEATHER_VARIABLES)
    now_utc = pd.Timestamp.now(tz="UTC").floor("h").tz_localize(None)
    return build_table(air, weather, now_utc)
