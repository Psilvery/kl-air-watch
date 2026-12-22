"""
Export M2's Ridge model to a portable JSON file for the app (models/M2_ridge_v2.json).

Reproduces 03_Model_Building/M2/M2_linear_regression_v2.ipynb exactly:
  - data:     01_Data_Preprocessing/hourly_api_weather_v2.csv (copy in data/)
  - features: the 29 agreed features (app/features.py, same code as the notebook)
  - target:   highest API from t+1 to t+24
  - split:    chronological 80/20, 24-sample gap; tuning only on the training part with
              TimeSeriesSplit(n_splits=4, gap=24), same alpha grid as the notebook
  - model:    StandardScaler + Ridge, refit on the training part (the model the test scores describe)
Then checks the exported model against M2's delivered test predictions and stops if they differ.

A linear model is just numbers, so the app only needs pandas/numpy to use it (no scikit-learn,
no pickle, no version lock). This script itself needs scikit-learn.

Run from the 04_Data_Product folder:   python tools/export_ridge_model.py
"""
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hourly_api_weather_v2.csv"
M2_PREDICTIONS = ROOT / "data" / "model_results" / "test_predictions.csv"
OUT = ROOT / "models" / "M2_ridge_v2.json"

spec = importlib.util.spec_from_file_location("features", ROOT / "app" / "features.py")
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)

df = pd.read_csv(DATA)
df["time_myt"] = pd.to_datetime(df["time_myt"])
df = df.sort_values("time_myt").reset_index(drop=True)
assert (df["time_myt"].diff().dropna() == pd.Timedelta(hours=1)).all(), "hours must be continuous"

X = features.build_features(df).reset_index(drop=True)
y = df["api"].rolling(24).max().shift(-24)
t = df["time_myt"]
# drop the first 24 hours (features need 24 hours of history) and the last 24 (no complete target)
X = X.iloc[24:-24]
y = y.iloc[24:-24]
t = t.iloc[24:-24]
assert X.shape[1] == 29 and not X.isna().any().any() and not y.isna().any()

cut = int(len(X) * 0.8)
X_train = X.iloc[:cut - 24]          # 24-sample gap between training and test
y_train = y.iloc[:cut - 24]
X_test = X.iloc[cut:]
y_test = y.iloc[cut:]
t_test = t.iloc[cut:]

search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                      {"ridge__alpha": np.logspace(-2, 4, 25)},
                      cv=TimeSeriesSplit(n_splits=4, gap=24),
                      scoring="neg_root_mean_squared_error", refit=True, n_jobs=1)
search.fit(X_train, y_train)
model = search.best_estimator_
scaler = model[0]          # StandardScaler
ridge = model[-1]          # Ridge
pred = model.predict(X_test)

# ---- check against M2's delivered predictions (same test hours, same model) --------------
m2 = pd.read_csv(M2_PREDICTIONS)
# all times are Malaysia times; an earlier M3 file marked them with a wrong "Z" (UTC), so any "T"/"Z" is removed
m2["time"] = pd.to_datetime(m2["time"].astype(str).str.replace("Z", "").str.replace("T", " "))
ours = pd.DataFrame({"time": t_test.to_numpy(), "pred": pred})
check = ours.merge(m2[["time", "Ridge"]], on="time")
max_diff = float((check["pred"] - check["Ridge"]).abs().max())
if len(check) != len(t_test) or max_diff > 1e-6:
    sys.exit(f"STOP: export does not match M2's test predictions (rows {len(check)}, max diff {max_diff})")

# ---- portable model: prediction = intercept + sum(coef * (x - mean) / scale) ----------------
resid = y_test.to_numpy() - pred
card = {
    "model_name": "Ridge regression (M2)",
    "type": "linear_standardised",
    "target": "highest API from t+1 to t+24 (forecast made at hour t)",
    "features": list(X.columns),
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "coef": ridge.coef_.tolist(),
    "intercept": float(ridge.intercept_),
    "alpha": float(search.best_params_["ridge__alpha"]),
    "training": {"samples": int(len(X_train)),
                 "first_forecast_hour": str(t.iloc[0]), "last_forecast_hour": str(t.iloc[cut - 25])},
    "test": {"samples": int(len(X_test)),
             "first_forecast_hour": str(t_test.iloc[0]), "last_forecast_hour": str(t_test.iloc[-1]),
             "MAE": round(float(mean_absolute_error(y_test, pred)), 3),
             "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
             "R2": round(float(r2_score(y_test, pred)), 3),
             "error_q10": round(float(np.quantile(resid, 0.10)), 2),
             "error_q90": round(float(np.quantile(resid, 0.90)), 2)},
    "check": {"matches_M2_test_predictions": True, "max_abs_difference": max_diff},
    "source": "03_Model_Building/M2/M2_linear_regression_v2.ipynb (reproduced by tools/export_ridge_model.py)",
    "exported": str(date.today()),
    "software": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(card, indent=2), encoding="utf-8")
print(f"alpha {card['alpha']}, test MAE/RMSE/R2 {card['test']['MAE']}/{card['test']['RMSE']}/{card['test']['R2']}")
print(f"matches M2's test predictions: max difference {max_diff:.2e}")
print("wrote", OUT)
