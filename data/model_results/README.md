# 模型结果文件（M2 / M3 → M5）

应用的第 4 页（Back-test）和第 6 页（Model performance）直接读取这个文件夹里的 CSV。
文件不存在时，对应部分会显示"暂无结果"的提示，不会报错。

## 统一口径（M2/M3 已确定）

- **预测目标**：在每个小时 t，预测 **t+1 到 t+24 这 24 小时内的最高 API**。每个 t 对应一个数，不是 24 个逐小时值，也不是按日历日计算的每日最大值。
- **基线（Persistence）**：t 之前 24 小时（含 t）的最高 API。
- **测试集**：按时间顺序切分，最后 447 个预测时点（2026-10-17 09:00 至 11-04 23:00），训练集和测试集之间留 24 小时间隔。
- **选模型**：看训练期的时间序列交叉验证 RMSE（4 折，间隔 24），Ridge 最低（29.739），所以 Ridge 是主模型。测试集只用来做最后的检验，不用来选模型。

## 当前文件和来源（2026-12-22 更新：M3 重新训练后的版本）

| 应用读取的文件名 | 来自 | 内容 |
|---|---|---|
| `model_comparison.csv` | M3 `m3_outputs_v4/M3_model_comparison.csv` | 6 个模型（OLS、Ridge、Lasso、Random Forest、XGBoost、Persistence）在测试集上的 MAE、RMSE、R² |
| `test_predictions.csv` | M3 `m3_outputs_v4/M3_test_predictions.csv` | 测试集每个预测时点的实际值和 6 个模型的预测值 |
| `high_api_check.csv` | M3 `m3_outputs_v4/M3_high_api_check.csv` | 实际值 > 200 的 76 个测试时点：命中数、误报数、平均误差 |
| `model_selection.csv` | M3 `m3_outputs_v4/M3_model_selection.csv` | 训练期交叉验证 RMSE 和排名，旁边是测试集成绩 |
| `feature_importance.csv` | M3 `m3_outputs_v4/M3_feature_importance.csv` | 随机森林（`rf_importance`）和 XGBoost（`xgb_gain`）的特征重要性 |
| `ridge_coefficients.csv` | M2 `m2_outputs_v2/M2-ridge_coefficients.csv` | 标准化后的 Ridge 系数（M3 没有这个文件，所以仍用 M2 的） |

以上文件都是原文件的**直接复制（逐字节一致，没有改过任何数字）**，只是换成了固定的文件名。原文件在 `03_Model_Building/M3/m3_outputs_v4/`。M3 保留了旧的 `m3_outputs_v2/` 作为历史版本，两个文件夹里的结果完全相同（v4 只改了脚本里的路径和文件名）。
M3 的 OLS、Ridge、Lasso、Persistence 列与 M2 的文件完全相同（最大差异 5.7×10⁻¹⁴），所以 M3 的表已经包含了 M2 的结果，不需要再合并。

12-22 M3 修正了时区读入和降雨累计的写法，固定了 XGBoost 的随机种子，然后重新训练。OLS、Ridge、Lasso、基线的数字不变；随机森林和 XGBoost 的成绩有小幅变化：
- XGBoost：测试 MAE 24.18、RMSE 28.51、R² 0.580；76 个高污染时点抓到 19 个、误报 2 个（原来是 15 个、2 个）
- 随机森林：测试 MAE 24.73、RMSE 28.72、R² 0.573；抓到 14 个、误报 0 个（原来是 16 个、0 个）
- 主模型仍是 Ridge（训练期交叉验证 RMSE 29.74，最低）

模型文件在 `models/` 文件夹：`M2_ridge_v2.json`（由 `tools/export_ridge_model.py` 生成）和 `M3_xgb_final.json`（M3 的 `xgb_final.json` 原样复制）。
随机森林：M3 现在把 500 棵树导出成了 `rf_trees.csv`（12.8 MB），配套 `rf_predict.py` 可以在 Python 里预测。应用的实时预警按 M3 的建议仍用 XGBoost（抓到的高污染时点最多），所以没有放进应用；随机森林的测试结果照常在第 4、6 页显示。

## 各文件格式

### 1. model_comparison.csv
```
Model,MAE,RMSE,R2
OLS,22.991,28.142,0.59
...
Persistence (baseline),26.393,31.947,0.472
```
- 名称里含 `Persistence` 或 `baseline` 的行会被当作基线，图中显示为灰色。
- 应用按行的顺序给每个模型分配固定颜色，所以**不要按成绩重新排序**，否则颜色会跟着变。

### 2. test_predictions.csv
```
time,actual,OLS,Ridge,Lasso,Random Forest,XGBoost,Persistence (baseline)
2026-10-17 09:00:00,180.78,178.22,171.85,168.48,171.88,183.64,194.74
...
```
- `time` = 预测时点 t；`actual` = t+1 到 t+24 的实际最高 API。除 `time`、`actual` 以外的每一列都被当作一个模型。
- 时间都是**马来西亚时间**。M3 之前的文件写成 `2026-10-17T09:00:00Z`（"Z"是错误的 UTC 标记），12-22 的新版已改成不带时区的本地时间。应用和核对脚本两种格式都能正确读取。

### 3. high_api_check.csv
列名必须保持：`Model, MAE_when_actual_over_200, Mean_error_when_actual_over_200, High_cases_caught, High_cases, False_alerts`

### 4. model_selection.csv
`Model, CV_RMSE, CV_Rank, Test_MAE, Test_RMSE, Test_R2, ...`（应用用前 6 列）

### 5. feature_importance.csv
`feature, rf_importance, xgb_gain`

### 6. ridge_coefficients.csv
两列：特征名、带正负号的系数（列名不限，应用按顺序读第一、二列）。

## 以后结果更新时怎么做

1. 把新文件复制到这里，**改成上表中的固定文件名**，覆盖旧文件；同时更新上面的来源表。
2. 测试集必须仍是同一批 447 个时点，否则第 4 页的回放和第 6 页的对比会不一致。
3. 如果 XGBoost 重新训练了，同时把新的 `xgb_final.json` 复制成 `models/M3_xgb_final.json`（12-22 已经这样更新过一次）。
4. 运行 `05_Reproducibility/M5_check_results.py`，确认应用里的文件和 03 文件夹里的原文件一致、模型文件能重现测试集预测。
