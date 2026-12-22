"""
DOE APIMS sub-indices and hourly API, copied from 01_Data_Preprocessing/01_data_prep_eda.py (M1),
so that live data are turned into API exactly like the training data.

Input: hourly table with a time_utc column and pm25, pm10, co, no2, so2, o3 in µg/m³ (Open-Meteo units).
Rules (unchanged from M1):
  - PM2.5 / PM10: 24-hour rolling mean (at least 18 hours); CO / O3: 8-hour rolling mean (at least 6)
  - SO2 / NO2: 1-hour values; gases converted to ppm at 25 °C, 1 atm: ppm = µg/m³ × 24.45 / MW / 1000
  - O3 sub-index = larger of the 8-hour and the 1-hour index (1-hour only from 0.125 ppm)
  - API = highest of the six sub-indices
"""
import numpy as np
import pandas as pd

MW = {"so2": 64.066, "no2": 46.0055, "o3": 47.998, "co": 28.010}
UGM3_TO_PPM = {k: 24.45 / v / 1000.0 for k, v in MW.items()}

# DOE APIMS breakpoint tables: (upper limit, concentration low, concentration high, index low, index high)
SI_PM25 = [(12.1, 0.0, 12.0, 0, 50), (50.5, 12.1, 50.4, 51, 100), (55.5, 50.5, 55.4, 101, 150),
           (150.5, 55.5, 150.4, 151, 200), (250.5, 150.5, 250.4, 201, 300),
           (350.5, 250.5, 350.4, 301, 400), (500.5, 350.5, 500.4, 401, 500)]
SI_PM10 = [(55.0, 0.0, 54.0, 0, 50), (155.0, 55.0, 154.0, 51, 100), (255.0, 155.0, 254.0, 101, 150),
           (355.0, 255.0, 354.0, 151, 200), (425.0, 355.0, 424.0, 201, 300),
           (505.0, 425.0, 504.0, 301, 400), (605.0, 505.0, 604.0, 401, 500)]
SI_SO2 = [(0.036, 0.000, 0.035, 0, 50), (0.076, 0.036, 0.075, 51, 100), (0.186, 0.076, 0.185, 101, 150),
          (0.305, 0.186, 0.304, 151, 200), (0.605, 0.305, 0.604, 201, 300),
          (0.805, 0.605, 0.804, 301, 400), (1.005, 0.805, 1.004, 401, 500)]
SI_NO2 = [(0.054, 0.000, 0.053, 0, 50), (0.101, 0.054, 0.100, 51, 100), (0.361, 0.101, 0.360, 101, 150),
          (0.650, 0.361, 0.649, 151, 200), (1.250, 0.650, 1.249, 201, 300),
          (1.650, 1.250, 1.649, 301, 400), (2.050, 1.650, 2.049, 401, 500)]
SI_CO = [(4.5, 0.0, 4.4, 0, 50), (9.5, 4.5, 9.4, 51, 100), (12.5, 9.5, 12.4, 101, 150),
         (15.5, 12.5, 15.4, 151, 200), (30.5, 15.5, 30.4, 201, 300),
         (40.5, 30.5, 40.4, 301, 400), (50.5, 40.5, 50.4, 401, 500)]
SI_O3_8H = [(0.060, 0.000, 0.059, 0, 50), (0.076, 0.060, 0.075, 51, 100), (0.096, 0.076, 0.095, 101, 150),
            (0.116, 0.096, 0.115, 151, 200), (0.375, 0.116, 0.374, 201, 300)]
SI_O3_1H = [(0.165, 0.125, 0.164, 101, 150), (0.205, 0.165, 0.204, 151, 200), (0.405, 0.205, 0.404, 201, 300),
            (0.505, 0.405, 0.504, 301, 400), (0.605, 0.505, 0.604, 401, 500)]


def sub_index(x: pd.Series, table: list) -> pd.Series:
    """Piecewise-linear DOE sub-index, limited to 0-500 (same as M1)."""
    out = pd.Series(np.nan, index=x.index, dtype="float64")
    remaining = x.notna()
    for x_hi, bp_lo, bp_hi, i_lo, i_hi in table:
        mask = remaining & (x < x_hi)
        out.loc[mask] = (i_hi - i_lo) / (bp_hi - bp_lo) * (x.loc[mask] - bp_lo) + i_lo
        remaining = remaining & ~mask
    if remaining.any():  # above the last breakpoint: continue the last segment, then cap at 500
        x_hi, bp_lo, bp_hi, i_lo, i_hi = table[-1]
        out.loc[remaining] = (i_hi - i_lo) / (bp_hi - bp_lo) * (x.loc[remaining] - bp_lo) + i_lo
    return out.clip(lower=0, upper=500)


def add_api(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the six sub-indices, the hourly API and the dominant pollutant."""
    d = df.set_index("time_utc")
    pm25_24h = d["pm25"].rolling("24h", min_periods=18).mean()
    pm10_24h = d["pm10"].rolling("24h", min_periods=18).mean()
    co_8h = d["co"].rolling("8h", min_periods=6).mean()
    o3_8h = d["o3"].rolling("8h", min_periods=6).mean()
    o3_1h_ppm = d["o3"] * UGM3_TO_PPM["o3"]

    si = pd.DataFrame(index=d.index)
    si["si_pm25"] = sub_index(pm25_24h, SI_PM25)
    si["si_pm10"] = sub_index(pm10_24h, SI_PM10)
    si["si_so2"] = sub_index(d["so2"] * UGM3_TO_PPM["so2"], SI_SO2)
    si["si_no2"] = sub_index(d["no2"] * UGM3_TO_PPM["no2"], SI_NO2)
    si["si_co"] = sub_index(co_8h * UGM3_TO_PPM["co"], SI_CO)
    o3_8h_index = sub_index(o3_8h * UGM3_TO_PPM["o3"], SI_O3_8H)
    o3_1h_index = sub_index(o3_1h_ppm, SI_O3_1H).where(o3_1h_ppm >= 0.125)
    si["si_o3"] = pd.concat([o3_8h_index, o3_1h_index], axis=1).max(axis=1, skipna=True)

    cols = ["si_pm25", "si_pm10", "si_so2", "si_no2", "si_co", "si_o3"]
    out = df.copy()
    for c in cols:
        out[c] = si[c].to_numpy()
    out["api"] = si[cols].max(axis=1, skipna=True).to_numpy()
    # hours with no pollutant data at all (e.g. missing hours) get no API and no dominant pollutant
    out["dominant"] = si[cols].fillna(-1).idxmax(axis=1).str.replace("si_", "", regex=False).to_numpy()
    out.loc[out["api"].isna(), "dominant"] = np.nan
    return out
