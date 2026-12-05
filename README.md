# SmartShelf - Predictive Stockout Forecasting and Intelligent Restocking

SmartShelf analyses hourly-annotated fresh-retail sales (FreshRetailNet-50K), forecasts demand, predicts
next-day stockouts with Logistic Regression, classifies restocking priority with a Decision Tree, and presents
everything in a 7-page Streamlit dashboard.

> **Status:** all code is implemented and passes 70 automated tests on **synthetic** data. It has **not yet been run on the
> real dataset** (the build environment could not reach Hugging Face). See [Real-data verification](#real-data-verification-checklist).
> No metric in this repository is a real-data result until you run the pipeline on the real data yourself.

## What it does

## What it does

| Module | Method |
|---|---|
| Demand forecasting | Naive, Seasonal Naive, Moving Average (baselines); Exponential Smoothing, Holt-Winters, ARIMA(1,1,1) – selected using **validation MAE** |
| Stockout prediction | Logistic Regression to predict stockout probability, with threshold tuning for recall (F2), and Low/Medium/High risk classification |
| Restocking priority | Decision Tree (3 classes) compared with a rule-based baseline, supported by a transparent scoring engine |
| Dashboard | 7 interactive pages: Overview, Product Analysis, Demand Forecasting, Stockout Risk, Intelligent Restocking, Model Performance, and Data Explorer |

**Prediction target (from real labels, nothing invented):** *will this store-product have at least one out-of-stock hour
(06:00-22:00, `stock_hour6_22_cnt > 0`) tomorrow?* Features use only information up to today. Splits are chronological
with embargoes: **the test set is the official evaluation period** (labels for 2024-06-26 to 2024-07-02), validation is the 14 days before it, training is everything earlier. Scaling and imputation are fitted on the training split only.

**What the dataset cannot tell us:** inventory on hand, lead times, safety stock. Restocking "cover" uses clearly labelled,
user-configurable assumptions (`config/settings.py`). Sales are normalised units, and are censored on stockout days.

## Setup on Windows (PowerShell, VS Code)

Requirements: Python 3.10+ (3.11/3.12 recommended) from python.org with "Add to PATH" ticked. About 1.5 GB free disk.

```powershell
# 1. Open the folder in VS Code, then open its terminal (Terminal > New Terminal)
cd path\to\SmartShelf

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If PowerShell blocks the script:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the tests (should end with "78 passed")
python -m pytest -q
```

In VS Code choose the interpreter `.venv` (Ctrl+Shift+P > "Python: Select Interpreter").

## Run on the real dataset

One script downloads both files into `data\raw\`, verifies them (size, opens with PyArrow), inspects schema / dates / stockout
labels, builds a 500-series sample and trains everything:

```powershell
# download + verify + inspect only (about 1 GB; safe to re-run, interrupted downloads resume)
python scripts/fetch_and_inspect.py

# download + inspect + sample + train all models  (recommended first run)
python scripts/fetch_and_inspect.py --build-sample --run-pipeline

# start the dashboard (opens http://localhost:8501)
streamlit run app.py
```

Result files: `data\raw\train.parquet`, `data\raw\eval.parquet`, `data\raw\inspection_report.json`.
**If anything fails or looks wrong, send me the printed output and `inspection_report.json`** and I will fix the code.

Useful options: `--n-series 2000` (bigger sample), `--n-series 0` (all complete series, needs lots of RAM),
`python scripts/run_pipeline.py --n-jobs -1` (parallel forecasting), `--horizon-days 2` (stockout within 2 days).
The raw files are streamed in batches, so the 4.5M-row training file is never loaded whole; the model sample is a random,
seeded subset of **complete** series (the manifest records exactly which).

Manual alternative: download
https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet and `.../eval.parquet`
into `data\raw\` yourself, then run the same script (it detects and verifies existing files).

### Software testing with synthetic data (never for results)

```powershell
python scripts/make_synthetic_data.py
python scripts/run_pipeline.py --sample data/samples/synthetic_sample.parquet --allow-synthetic
```
This writes a separate `synthetic_sample.parquet` (it can never replace your real sample) and the pipeline refuses synthetic
samples unless you pass `--allow-synthetic`. It **overwrites `outputs/` and `models/`**, so re-run the real pipeline afterwards.
The dashboard shows a red banner whenever synthetic data is loaded. Never quote those numbers.

## Project structure

```
app.py                      Streamlit entry point
config/settings.py          paths, dataset ids, model settings, business assumptions
scripts/                    fetch_and_inspect.py (main), download_data.py, run_pipeline.py, make_synthetic_data.py
src/data/                   load_data (download+sample), preprocess (clean+validate), features (leakage-safe), synthetic
src/analysis/eda.py         EDA tables, figures, computed findings
src/forecasting/            baseline.py, demand_model.py (models, backtest, selection)
src/prediction/             stockout_model.py (Logistic Regression), priority_tree.py (Decision Tree)
src/alerts/restock_priority.py   restocking recommendation engine
src/evaluation/evaluate.py  forecast + classification metrics
src/pipeline.py             end-to-end training pipeline
dashboard/                  one module per page + common helpers
tests/                      70 unit and integration tests
PROJECT_DOCUMENTATION.md     academic documentation and diagrams
docs/                       VIVA_AND_PRESENTATION.md, PROGRESS.md
models/  outputs/  data/    generated artefacts (git-ignored)
```

## Configuration

Edit `config/settings.py` (`PipelineConfig`) and re-run `run_pipeline.py`: horizon, split fractions, severity cut-off,
recall weight (`f_beta`), forecast methods, restocking weights, **`lead_time_days` and `safety_factor` (assumptions)**.
Set the environment variable `SMARTSHELF_HOME` to relocate data/models/outputs.

## Real-data verification checklist

These could not be checked in the build environment and must be confirmed on your first real run:

- [ ] `download_data.py` completes; the sample has the expected ~97 days per series (train 90 + eval 7 is assumed from the dataset card).
- [ ] Data Explorer > Data quality shows **"hours_stock_status verified"** (match rate >= 95%). If not, the hourly charts are unreliable; tell me the printed match rates.
- [ ] Hourly sales sum matches daily `sale_amount` (shown in the same panel).
- [ ] Class balance of the stockout target is sensible (dataset card says ~20% stockout data); check Model Performance.
- [ ] Logistic Regression beats the "persistence" baseline; if not, the report must say so honestly.
- [ ] Forecast evaluation has few or no fall-backs (Model Performance > Demand forecasting).
- [ ] Runtime/memory on your PC at 500 and 2000 series.
- [ ] Dashboard pages render with real data (tested headlessly on synthetic data only).

## Limitations

Censored demand; ~90 days of history per series; no inventory/lead-time data; a sample of the full dataset; heuristic
(not learned) priority weights; a single chronological test window. The optional shelf-image (computer vision) module is
**not implemented** - it was intentionally left out to keep the predictive core rigorous.

## Licence and citation

Data: CC BY 4.0, Dingdong-Inc. Cite: Wang et al., "FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for
Latent Demand Recovery and Forecasting in Fresh Retail", arXiv:2505.16319 (2025).

## Put it on GitHub

```powershell
git init
git add .
git commit -m "SmartShelf initial commit"
git branch -M main
git remote add origin https://github.com/ayesha-414/Smart-Shelf.git
git push -u origin main
```
