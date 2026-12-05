# Viva questions, presentation outline and demo steps

## Viva Q&A
**Why is this task valid?** The dataset has verified hourly out-of-stock annotations, so the label is observed, not invented.

**What exactly is predicted?** Whether a store-product has at least one out-of-stock hour (06-22h) tomorrow, using data up to today.

**Why Logistic Regression?** It outputs probabilities, trains fast, and coefficients are interpretable as odds ratios.

**How did you handle class imbalance?** `class_weight=balanced` plus a validation-tuned threshold maximising F2.

**Why favour recall?** A missed stockout (lost sales) costs more than an unnecessary alert.

**How do you avoid data leakage?** Rolling features end at day t; targets use future days only as labels; chronological split with an
embargo; scaler/imputer fitted on train only; test used once. A unit test proves future changes do not alter past features.

**Why not a random train/test split?** It would let the model see the future of the same series; time-dependent tasks need chronological splits.

**Why these forecasting models?** Daily data with weekly seasonality and about 90 days per series suit exponential smoothing,
Holt-Winters and ARIMA; naive baselines show whether complexity helps. Selection is by validation MAE.

**What is censored demand?** Sales stop when stock runs out, so observed sales underestimate demand; we report MAE on non-stockout days too.

**How is the Decision Tree used, and is its target real?** It classifies next-day stockout severity (0, 1-4, >=5 hours), derived from the
observed hours column. It is compared with a rule baseline.

**You have no inventory data - how do you recommend restocking?** By ranking risk and demand; cover quantities use labelled,
configurable assumptions and are never presented as real stock levels.

**What are the limitations?** Listed in Section 17 of the documentation.

**How do you know the results are real?** All metrics are computed by the pipeline from the data and saved to `outputs/metrics.json`;
the dashboard reads them. Synthetic data triggers a warning banner.

**What would you do next?** Latent-demand recovery, rolling backtests, a global gradient-boosted forecaster.

## Presentation outline (about 12 slides)
1. Title and problem 2. Why stockouts matter 3. Dataset (what is and is not in it) 4. Pipeline architecture 5. Preprocessing and
verification 6. EDA highlights 7. Forecasting method and results 8. Stockout model (target, split, leakage controls) 9. Stockout results
(confusion matrix, recall, baseline) 10. Decision tree and restocking engine 11. Dashboard demo 12. Limitations, future work, conclusion.

## Demonstration steps
1. `streamlit run app.py`. 2. Overview: KPIs and top-10 list. 3. Stockout Risk: open the top series and show feature contributions.
4. Forecasting: compare two methods for the same series. 5. Restocking: filter High, show reasons and assumptions. 6. Model Performance:
confusion matrix and baseline comparison. 7. Data Explorer: show the verification message and quality report.
