# SmartShelf code audit (verified)

**Audited:** the SmartShelf source tree in my workspace (the same code as `SmartShelf_v4.zip` plus the fixes listed here). I read the core
files, traced data flow, ran `pyflakes`, ran the test suite (**78 passed**) and ran extra checks on a synthetic dataset built on your real
calendar (train 2024-03-28 to 06-25, eval 06-26 to 07-02).
**Not audited:** your own copy of the zip, your `freshretail_sample.parquet`, `inspection_report.json`, or any run on real data. Facts about the
real data (dates, 500-series sample, stockout rates) are the figures you reported; I did not verify them. No metric from synthetic data appears here.

An earlier version of this file (written before this verification) claimed the split bug and several fixes. I re-checked each claim below
rather than trusting it.

## Part 1 - Overall verdict

**Ready to run, with small fixes applied in this patch.** The central methodology requirement is met: the stockout model, Decision Tree and
forecasting all use the official evaluation week as their test period (verified by test, see Part 4). Nothing has been run on the real data yet,
so a first real run may still expose data-specific issues.

## Part 2 - File-by-file result

| File | Result | Concern | Action |
|---|---|---|---|
| `config/settings.py` | OK | none | - |
| `src/data/load_data.py` | **Fixed** | an unreadable existing raw file could be silently replaced; a new file replaced the old one before being verified | never replaces unreadable files without `--force`; new download verified before it replaces anything |
| `src/data/preprocess.py` | OK | none found; raw files are only read | - |
| `src/data/features.py` | OK (verified) | `chronological_split` now uses `split_source` (official eval) | - |
| `src/data/inspect_raw.py`, `scripts/fetch_and_inspect.py` | OK | read-only; writes only `inspection_report.json` | - |
| `src/forecasting/*` | OK (verified) | validation 06-19..06-25, test 06-26..07-02; selection by validation MAE only | - |
| `src/prediction/stockout_model.py` | **Improved** | an F2-tuned threshold at ~44% prevalence can flag nearly every row; no uncertainty reported | warning notes + series-level bootstrap intervals |
| `src/prediction/priority_tree.py` | OK | label is derived, not business urgency (documented) | - |
| `src/alerts/restock_priority.py` | OK | heuristic weights; `assumed_lead_time_need_units` is not inventory | - |
| `src/evaluation/evaluate.py` | **Extended** | formulas verified by unit tests | added `cluster_bootstrap_ci` |
| `src/pipeline.py` | **Fixed** | `--allow-synthetic` could overwrite real-data results in `outputs/` | refuses when `outputs/` holds real results |
| `dashboard/model_performance.py` | **Extended** | did not show warnings or uncertainty | shows notes and intervals |
| `app.py`, other `dashboard/*` | OK | all seven pages render headlessly (synthetic data) | open once in a browser |
| `tests/*` | **Extended** | 70 -> 78 tests | official-split, leakage, bootstrap, download-safety tests |

## Part 3 - Problems, ranked

**Critical:** none remaining. (Earlier critical issue - test set not the official evaluation week - verified fixed.)

**High**
1. *(fixed)* Synthetic results could overwrite real `outputs/`.
2. *(fixed)* Raw-file safety in the download code (above).
3. *(fixed)* At ~44% prevalence, high recall can be an artefact of flagging nearly everything; the model now reports an explicit warning when
   the alert rate exceeds 85%, when F2 does not beat "always predict stockout", or when ROC-AUC does not beat "stockout today".

**Medium**
4. *(fixed)* Only 7 test label days: intervals now reported (resampling whole series).
5. *(open, cannot verify without real data)* The Decision Tree's "High" class (>= 5 stockout hours) may be a large share at ~44% prevalence;
   check the class counts on the Model Performance page.
6. *(open)* Restocking weights (0.6 / 0.2 / 0.2) and thresholds are heuristics, not validated. Say so in the report.
7. *(open)* Logistic Regression and Decision Tree use the same features, so they are not independent evidence.

**Low**
8. Rolling features count rows, not calendar days (identical on complete series; `preprocess` reports date gaps).
9. Next-day discount/holiday flags (possibly known in advance) are not used as features.
10. Fixed ARIMA(1,1,1) order.

## Part 4 - Methodology (verified)

- **Split (verified by running it):** with horizon 1, train feature days 2024-03-28..06-09, validation 06-11..06-24, test 06-25..07-01, so test **label**
  days are 2024-06-26..07-02, exactly the official evaluation file. Horizon 2 also works. No train label reaches validation, no validation label
  overlaps test labels, and changing evaluation-period data cannot change any training or validation feature or label.
- **Logistic Regression (CO3):** imputer and scaler are inside the pipeline (train only); C chosen on validation ROC-AUC; threshold chosen on validation
  F2; test used once. Baselines: always-no, always-yes, "stockout today", "7-day stockout rate >= 0.5".
- **Forecasting (CO4):** horizon 7; test window equals the official evaluation week (reported as `test_window_is_official_eval`); forecasts clipped at 0;
  failed fits fall back to naive and are counted; sales are censored on stockout days, so MAE on non-stockout days is also reported.
- **Decision Tree (CO5):** labels derived from next-day `stock_hour6_22_cnt` (Low 0 h, Medium 1-4 h, High >= 5 h); depth tuned on validation macro-F1;
  test used once; baselines are "today's class" and majority class.
- **Leakage:** `sale_today` and `stockout_hours_today` are valid because predictions are made at the end of day t.

## Part 5 - Pipeline and dashboard

Order: sample -> clean -> features/split -> LR -> tree -> forecasts -> scoring -> recommendations; models reload and reproduce saved scores (test).
Raw files are opened read-only by sampling and the pipeline. Re-running overwrites only `data/processed`, `models`, `outputs`. All seven pages render
without exceptions on synthetic data; missing files give guidance. The dashboard labels observed, derived, predicted and assumed values.

## Part 6 - Code fixes

Changed in this patch (complete files): `src/data/load_data.py`, `src/pipeline.py`, `src/evaluation/evaluate.py`,
`src/prediction/stockout_model.py`, `dashboard/model_performance.py`, `tests/test_download.py`, new `tests/test_audit_fixes.py`,
`README.md`, `docs/AUDIT_REPORT.md`, `docs/PROGRESS.md`.

## Part 7 - Execution sequence (PowerShell, from the project folder)

```powershell
Expand-Archive -Path "$HOME\Downloads\SmartShelf_patch2.zip" -DestinationPath . -Force   # does not touch data\
.\.venv\Scripts\Activate.ps1
python -m pytest -q                                   # expect: 78 passed
python scripts/fetch_and_inspect.py --build-sample    # verify raw files, rebuild the 500-series sample (seed 42)
python scripts/run_pipeline.py --n-jobs -1            # train everything on the real sample
streamlit run app.py
```
During the pipeline run check the line `split mode: official_eval ... test labels cover ['2024-06-26', '2024-07-02']`.

## Part 8 - Submission checklist

- [ ] 78 tests pass on your machine.
- [ ] `inspection_report.json`: encoding verified, no unexpected columns, 97 days per sampled series.
- [ ] Pipeline prints `split mode: official_eval` and the test labels above.
- [ ] Model Performance page: read recall together with precision, lift, alert rate and the intervals; read any warning notes; compare with every baseline, including when the model does not beat them.
- [ ] Decision Tree class counts checked; "High" share is plausible.
- [ ] Forecast fallbacks are few; selected method justified by validation MAE.
- [ ] Real numbers copied into Section 15 of `PROJECT_DOCUMENTATION.md`.
- [ ] Report states: derived priority label, heuristic restocking weights, assumed lead time and safety factor, censored sales, 7-day test window.
- [ ] No synthetic result appears in the report or screenshots.
- [ ] Dashboard checked in a browser; screenshots from the real run.
- [ ] Repository pushed to GitHub; `data/`, `outputs/`, `models/*.joblib` stay ignored.
