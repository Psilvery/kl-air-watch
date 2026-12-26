# Model results

Test-period results from the modelling team, used by the Back-test and Model performance pages.
The app needs all six files; if one is missing, it names the file instead of opening the pages.

Each file is an exact copy of a modelling output, saved under a fixed name
(source paths are in the project's `03_Model_Building` folder):

| File | Source | Content |
|---|---|---|
| `model_comparison.csv` | `M3/m3_outputs_v4/M3_model_comparison.csv` | Test MAE, RMSE and R² of OLS, Ridge, Lasso, Random Forest, XGBoost and the persistence baseline |
| `test_predictions.csv` | `M3/m3_outputs_v4/M3_test_predictions.csv` | Actual value and every model's forecast for each of the 447 test hours |
| `high_api_check.csv` | `M3/m3_outputs_v4/M3_high_api_check.csv` | The 76 test hours whose next 24 hours went above API 200: hits, false alerts and errors |
| `model_selection.csv` | `M3/m3_outputs_v4/M3_model_selection.csv` | Training-period cross-validation RMSE and rank, next to the test scores |
| `feature_importance.csv` | `M3/m3_outputs_v4/M3_feature_importance.csv` | Random Forest and XGBoost feature importance |
| `ridge_coefficients.csv` | `M2/m2_outputs_v2/M2-ridge_coefficients.csv` | Standardised Ridge coefficients |

## Definitions
- Target: at each hour t, the highest API from t+1 to t+24.
- Persistence baseline: the highest API in the 24 hours up to and including t.
- Test set: the last 447 forecast hours in time order (17 Oct 2026 09:00 – 4 Nov 2026 23:00, Malaysia time),
  after a 24-hour gap from the training period.
- Model choice: 4-fold time-series cross-validation (24-hour gap) on the training period. Ridge has the
  lowest CV RMSE, so it is the main model; the test set is only used for the final check.

## Columns
- `model_comparison.csv`: `Model, MAE, RMSE, R2`. The app finds the models by name: `Ridge`, `XGBoost`,
  `OLS`, `Lasso`, `Random Forest` and `Persistence (baseline)`. Keep these names in every file.
- `test_predictions.csv`: `time` (forecast hour t, Malaysia time), `actual` (highest API from t+1 to t+24),
  then one column per model.
- `high_api_check.csv`: `Model, MAE_when_actual_over_200, Mean_error_when_actual_over_200,
  High_cases_caught, High_cases, False_alerts`.
- `model_selection.csv`: `Model, CV_RMSE, CV_Rank, Test_MAE, Test_RMSE, Test_R2` (later columns are not used).
- `feature_importance.csv`: `feature, rf_importance` (Random Forest), `xgb_gain` (XGBoost).
- `ridge_coefficients.csv`: feature name and standardised coefficient (the app reads the first two columns).
