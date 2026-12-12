# 模型结果文件格式（M2 / M3 交给 M5）

把下面两个 CSV 放进这个文件夹（`data/model_results/`），Model performance 页面会自动显示。
文件不存在时，页面只显示基线成绩。

## 1. model_comparison.csv（必需）

每一行 = 一个模型 × 一种特征组合，所有模型都在**同一个测试期**上评估。

| 列名 | 必需 | 含义 |
|---|---|---|
| `model` | ✅ | 模型名称，如 `Naive baseline`、`Linear regression`、`Random forest`、`XGBoost` |
| `feature_set` | 建议 | 特征组合：`air_only`（只用空气数据）或 `air_weather`（空气 + 天气）。有这一列时页面会自动生成"加天气前后对比"表 |
| `MAE` | ✅ | 次日最大 API 的平均绝对误差 |
| `RMSE` | ✅ | 均方根误差 |
| `R2` | 可选 | R² |
| `category_accuracy` | 建议 | DOE 等级准确率，**百分数**（如 64.3） |
| `vu_recall` | 建议 | Very Unhealthy（API > 200）日被预测到的比例，**百分数** |

示例：
```
model,feature_set,MAE,RMSE,R2,category_accuracy,vu_recall
Naive baseline,air_only,25.5,33.1,0.12,60.7,42.9
Linear regression,air_only,24.0,30.2,0.25,64.3,28.6
Linear regression,air_weather,21.5,27.8,0.37,67.9,42.9
```
（数字仅为格式示例，不是结果）

注意：
- `feature_set` 同时有两种取值时，柱状图里 `air_weather` 那一组用深蓝色，便于对比。
- 列名大小写要完全一致。
- 测试期、指标的计算方式由 M2 的评估函数统一，M3 直接调用，保证可比。

## 2. feature_importance.csv（可选）

最终模型的特征重要性，页面显示前 12 个。

| 列名 | 含义 |
|---|---|
| `feature` | 特征名 |
| `importance` | 重要性数值（permutation importance、树模型自带的重要性或 SHAP 平均绝对值均可，报告里写清楚用的是哪种） |
