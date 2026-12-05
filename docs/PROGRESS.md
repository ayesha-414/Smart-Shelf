# SmartShelf progress checklist

Legend: [x] done and tested on synthetic data - [ ] needs real data or not built

## Implemented and tested (synthetic data only)
- [x] Project structure, configuration, requirements, .gitignore
- [x] Download + sampling scripts (memory-light, reproducible seed) - download itself **untested** (no network in build env)
- [x] Schema validation, cleaning, quality report, stockout-encoding verification
- [x] Leakage-safe features, chronological split with embargo
- [x] EDA tables/figures/findings
- [x] Forecasting: 3 baselines + exp. smoothing, Holt-Winters, ARIMA; validation-based selection
- [x] Logistic Regression stockout model, F2 threshold, risk categories, explanations
- [x] Decision Tree priority model vs rule and majority baselines
- [x] Restocking engine with labelled assumptions
- [x] 7-page Streamlit dashboard (all pages render headlessly without exceptions)
- [x] 78 pytest tests passing (unit + integration + dashboard render + download/inspection against a local mock server)
- [x] README, project documentation, viva Q&A, presentation outline

## Audit fixes applied (see docs/AUDIT_REPORT.md)
- [x] Chronological split now uses the official evaluation period as the test set (was proportional by date)
- [x] Synthetic data can no longer overwrite the real sample or silently feed the pipeline
- [x] Fairer baselines, alert rate, lift, Brier score and calibration; class weighting off by default
- [x] Forecast evaluation covers every sampled series; missing-output handling in the dashboard; manifest provenance

## Pending / needs your real-data run
- [ ] Run `python scripts/fetch_and_inspect.py --build-sample --run-pipeline` on your PC (build environment is blocked from Hugging Face: HTTP 403, retried 2026-11-01)
- [ ] Confirm every item in the README "Real-data verification" checklist
- [ ] Replace placeholders in documentation Section 15 with the real metrics (copy from the Model Performance page)
- [ ] Take real screenshots for the report/presentation
- [ ] Manual visual check of the dashboard in a browser (only headless-tested)

## Not built (deliberately)
- [ ] Computer-vision shelf module (optional in the brief; excluded to protect core quality)
- [ ] Rolling-origin backtesting, learned priority weights (future work)
