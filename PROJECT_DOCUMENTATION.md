# SmartShelf - Project Documentation

Predictive Analytics project. Sections 1-14 and 16-20 describe the implemented system. **Section 15 is intentionally a template:
results must be copied from your real-data run; no results are claimed here.**

## 1. Abstract
SmartShelf is a retail inventory analytics system built on FreshRetailNet-50K, a public dataset of daily and hourly fresh-food
sales annotated with verified hourly out-of-stock status. It forecasts demand with time-series methods, predicts the probability
of a next-day stockout with Logistic Regression, classifies restocking urgency with a Decision Tree, and ranks series for
replenishment in an interactive Streamlit dashboard.

## 2. Problem statement
Stockouts of perishable goods cause lost sales and customer dissatisfaction, yet observed sales stop when stock runs out, hiding
true demand. Managers need to know which products are likely to run out tomorrow and what to replenish first.

## 3. Motivation
Most retail datasets contain only sales, so stockouts must be guessed. FreshRetailNet-50K provides real stockout annotations,
enabling a scientifically valid supervised stockout-prediction task.

## 4. Objectives
1. Clean and validate the data. 2. Understand sales and stockout patterns. 3. Forecast demand per series. 4. Predict next-day stockout
probability. 5. Prioritise restocking. 6. Evaluate with proper chronological methodology. 7. Present results in a dashboard.

## 5. Existing system and limitations
Typical practice: reorder-point rules on historical averages, or sales-only forecasts that treat censored sales as demand
(underestimating it), with no probability of stockout and no explanation.

## 6. Proposed system
A pipeline that converts raw data into leakage-safe features, trains three model families, and exposes probabilities, forecasts and
ranked actions with reasons.

## 7. System architecture
```mermaid
flowchart LR
  HF[(Hugging Face parquet)] --> DL[download_data.py]
  DL --> SAMP[Sample 500 complete series]
  SAMP --> PRE[preprocess.py clean + validate]
  PRE --> FEAT[features.py leakage-safe features]
  PRE --> EDA[eda.py]
  FEAT --> LR[Logistic Regression]
  FEAT --> DT[Decision Tree]
  PRE --> FC[Forecasting models]
  LR --> RS[restock_priority.py]
  DT --> RS
  FC --> RS
  LR & DT & FC & RS --> OUT[(models/ + outputs/)]
  OUT --> UI[Streamlit dashboard 7 pages]
```

## 8. Dataset description
FreshRetailNet-50K (CC BY 4.0, Dingdong-Inc): 50,000 store-product daily series, about 90 training days plus an evaluation
split, 898 stores, 18 cities, about 865 perishable SKUs. Columns (from the dataset card): identifiers (city, store, category
levels, product), `dt`, `sale_amount`, `hours_sale` (24 values), `stock_hour6_22_cnt`, `hours_stock_status` (24 values),
`discount`, `holiday_flag`, `activity_flag`, `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`.
Sales are globally normalised. There is **no** inventory, lead time or safety stock.
Observed vs derived: `stockout_flag`, `dow`, `series_id` and all features/targets are derived (listed in the Data Explorer).

## 9. Data preprocessing
Type conversion; drop rows lacking key/date/label or with missing/negative sales (counted); remove duplicate series-days;
impute weather (city-day median), discount (1.0) and flags (0) with counts reported; verify the meaning of `hours_stock_status`
against `stock_hour6_22_cnt`; check hourly sales sum against daily sales; report extreme outliers (kept) and date gaps.

## 10. Exploratory data analysis
Daily trend and stockout rate, weekday pattern, hourly sales and out-of-stock profile, out-of-stock hour distribution,
promotion/holiday effects, top and bottom products, store-wise sales. Findings are generated from the data at run time.

## 11. Feature engineering
Using information up to day t only: today's stockout hours/flag, stockout rates over 3/7/14 days and expanding, mean stockout
hours (7d), days since last stockout, sales today/lag/means/std/trend, discount and its change, flags, weather, and the
weekday of day t+1 (a calendar fact known in advance).

## 12. Predictive modelling methodology
- **Target:** any out-of-stock hour (06:00-22:00) on day t+1 (configurable horizon). Label is the observed column; the final day of
  each series has no label and is excluded from training.
- **Split (official-evaluation mode):** test = feature days from E-1 so that every label day lies in the dataset's official evaluation file (E = first evaluation date; 2024-06-26 to 2024-07-02 for the label days); validation = the last 14 feature days whose labels end before E; training = feature days at least one horizon plus one day before validation starts. Rows whose label window straddles a boundary are dropped. If a sample has no evaluation rows, a proportional 60/20/20 split with the same embargo is used. The test set is untouched until the final report.
- **Logistic Regression:** median imputation + standardisation inside the pipeline (train-fit only), no class re-weighting by default (stockout prevalence is about 40-45%, so classes are only mildly imbalanced and probabilities stay close to calibrated; configurable), C tuned
  by validation ROC-AUC, threshold chosen on validation to maximise F2 (recall-weighted).
- **Risk categories:** High if p >= threshold, Medium if p >= 0.5 x threshold, else Low.
- **Decision Tree:** 3 classes from next-day stockout hours (0 / 1-4 / >=5 h; derived from the observed column); depth tuned by validation
  macro-F1; compared with a rule baseline (today's hours) and majority class.
- **Restocking score:** 0.6 x probability + 0.2 x forecast-demand percentile + 0.2 x 7-day stockout rate; final priority = higher of
  rule and tree. Weights are heuristic configuration.

## 13. Forecasting methodology
Daily data, weekly seasonality (period 7), horizon 7 days. Methods: naive, seasonal naive, 7-day moving average, simple exponential
smoothing, additive Holt-Winters, ARIMA(1,1,1). The last 14 days form validation then test windows; each method forecasts a window from
the data before it. Selection uses validation MAE only. Metrics: MAE, RMSE, wMAPE, bias, plus MAE on non-stockout days because
sales are censored on stockout days. Failed fits fall back to naive and are counted.

## 14. Model evaluation
Classification: confusion matrix, accuracy, precision, recall, F1, F2, ROC-AUC, PR-AUC, Brier score, calibration table, alert rate and lift, class balance, and four baselines (always-no, always-yes, persistence "stockout today", and "stockout on >= 50% of the last 7 days"). Recall alone is not enough: a model that flags almost every series has high recall but no value, so precision, lift and alert rate are read together. Priority tree: accuracy, macro-F1, per-class recall, versus baselines. Forecasting: as above.

## 15. Results and discussion - TO BE COMPLETED FROM YOUR REAL RUN
| Item | Value (copy from dashboard > Model Performance) |
|---|---|
| Sample size (series, days) | |
| Stockout prevalence train / val / test | |
| Logistic Regression test recall / precision / F1 / ROC-AUC | |
| Persistence baseline recall / precision | |
| Decision Tree macro-F1 vs rule baseline | |
| Selected forecasting method; test MAE / wMAPE | |

Discuss honestly: does the model beat persistence? What is the recall/precision trade-off? Which features dominate?

## 16. Dashboard explanation
Executive Overview (KPIs, risk and priority counts, trend, top-10 list, insights) - Product Analysis (history, stockout days, forecast) -
Demand Forecasting (live method comparison, backtest, global evaluation) - Stockout Risk (filters, distribution, per-series feature
contributions) - Intelligent Restocking (ranked table with reasons and assumptions, CSV export) - Model Performance (metrics, confusion
matrices, ROC, baselines, limitations) - Data Explorer (filters, quality report, EDA charts, CSV export).

## 17. Limitations
Censored demand; short history; no inventory/lead-time data; sample of the full data; heuristic priority weights; one test window;
normalised units; features are observed correlates, not causal drivers.

## 18. Future enhancements
Latent-demand recovery for censored days; rolling-origin evaluation; gradient-boosted global forecaster; learned priority weights
once inventory data exists; optional shelf-image module (SKU-110K) kept separate from the core pipeline.

## 19. Conclusion
SmartShelf demonstrates a leakage-safe predictive analytics workflow that turns real stockout labels into probabilities, forecasts and
actionable restocking priorities. Final conclusions must rest on the real-data results of Section 15.

## 20. References
Wang, Y. et al. (2025). FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in
Fresh Retail. arXiv:2505.16319. Dataset: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K (CC BY 4.0).
Libraries: scikit-learn, statsmodels, pandas, Plotly, Streamlit.

## Diagrams
### Project flowchart
```mermaid
flowchart TD
  A[Start] --> B[Download + sample data]
  B --> C[Validate schema + clean]
  C --> D{stock status encoding verified?}
  D -- no --> W[Warn user in dashboard]
  D -- yes --> E[Build features + chronological split]
  W --> E
  E --> F[Train + tune on validation]
  F --> G[Evaluate once on test]
  G --> H[Score latest day + forecast 7 days]
  H --> I[Rank restocking priority]
  I --> J[Dashboard]
```
### Data pipeline
```mermaid
flowchart LR
  R[raw train/eval parquet] --> S[select complete series] --> T[sample parquet + manifest]
  T --> U[daily table + hourly profile + quality json]
  U --> V[features + targets]
  V --> X[train / val / test]
```
### Model workflow
```mermaid
flowchart TD
  F[Features up to day t] --> LR[Logistic Regression: P stockout t+1]
  F --> DT[Decision Tree: priority class]
  H[Sales history] --> FM[Forecast models: demand t+1..t+7]
  LR --> SC[Priority score]
  FM --> SC
  DT --> MAX[max of rule and tree]
  SC --> MAX --> OUT[High / Medium / Low + action + reason]
```
### Data structures
`data/processed/daily.parquet` (one row per store-product-day), `hourly_profile.parquet` (24 rows), `outputs/recommendations.parquet`
(one row per series), `forecasts.parquet` (series x horizon), `metrics.json`, `run_metadata.json`, `models/*.joblib`.
