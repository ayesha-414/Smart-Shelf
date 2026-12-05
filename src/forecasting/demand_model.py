"""Demand forecasting: exponential smoothing, Holt-Winters, ARIMA + model selection.

Data facts that shape the design
--------------------------------
* The dataset is **daily** per store-product (plus hourly detail), so a 7-day
  horizon with weekly seasonality (period 7) is the natural choice.
* Each series has only ~90-97 days, enough for classical univariate models but
  not for heavy per-series learners.
* ``sale_amount`` is **censored** on stockout days (sales stop when stock runs
  out), so forecasts of *sales* tend to under-estimate true demand. Metrics are
  therefore also reported on non-stockout days only.

Evaluation protocol (chronological, no leakage)
-----------------------------------------------
last 2H dates are held out: H validation days, then H test days (H = horizon).
Every method forecasts the validation window from the history before it and the
test window from the history before it (train + validation). The method with
the lowest *validation* MAE is selected; test metrics are reported for all
methods but never used for selection.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import SERIES_KEYS, PipelineConfig
from src.evaluation.evaluate import forecast_metrics
from src.forecasting import baseline


# --------------------------------------------------------------------------
# Individual models
# --------------------------------------------------------------------------
def exp_smoothing(history: np.ndarray, horizon: int) -> np.ndarray:
    """Simple exponential smoothing (level only; alpha estimated)."""
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    fit = SimpleExpSmoothing(history, initialization_method="estimated").fit()
    return np.asarray(fit.forecast(horizon))


def holt_winters(history: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Additive Holt-Winters with weekly seasonality (needs >= 3 full weeks)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    if len(history) < 3 * season:
        return exp_smoothing(history, horizon)
    fit = ExponentialSmoothing(
        history, trend=None, seasonal="add", seasonal_periods=season, initialization_method="estimated"
    ).fit()
    return np.asarray(fit.forecast(horizon))


def arima(history: np.ndarray, horizon: int, order: Tuple[int, int, int] = (1, 1, 1)) -> np.ndarray:
    """ARIMA(1,1,1): one differencing removes level drift; AR/MA terms capture short memory."""
    from statsmodels.tsa.arima.model import ARIMA

    fit = ARIMA(history, order=order).fit()
    return np.asarray(fit.forecast(horizon))


METHODS: Dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "naive": baseline.naive,
    "seasonal_naive": baseline.seasonal_naive,
    "moving_average": baseline.moving_average,
    "exp_smoothing": exp_smoothing,
    "holt_winters": holt_winters,
    "arima": arima,
}

METHOD_LABELS = {
    "naive": "Naive (last value)",
    "seasonal_naive": "Seasonal naive (weekly)",
    "moving_average": "Moving average (7d)",
    "exp_smoothing": "Exponential smoothing",
    "holt_winters": "Holt-Winters (weekly)",
    "arima": "ARIMA(1,1,1)",
}


def forecast_series(method: str, history: Iterable[float], horizon: int) -> Tuple[np.ndarray, bool]:
    """Forecast one series. Returns ``(forecast, ok)``.

    On any numerical failure the naive forecast is returned with ``ok=False`` so
    callers can count fall-backs instead of crashing. Forecasts are clipped at 0
    because sales cannot be negative.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown forecasting method '{method}'. Choose from {list(METHODS)}.")
    h = np.asarray(list(history) if not isinstance(history, np.ndarray) else history, dtype=float)
    h = h[~np.isnan(h)]
    if h.size == 0:
        return np.zeros(horizon), False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = np.asarray(METHODS[method](h, horizon), dtype=float)
        if fc.shape != (horizon,) or not np.all(np.isfinite(fc)):
            raise ValueError("non-finite forecast")
        return np.clip(fc, 0.0, None), True
    except Exception:
        return np.clip(baseline.naive(h, horizon), 0.0, None), False


def _batch(method: str, hists: List[np.ndarray], horizon: int, n_jobs: int = 1) -> Tuple[np.ndarray, int]:
    if n_jobs != 1 and len(hists) > 1:
        from joblib import Parallel, delayed

        res = Parallel(n_jobs=n_jobs)(delayed(forecast_series)(method, h, horizon) for h in hists)
    else:
        res = [forecast_series(method, h, horizon) for h in hists]
    preds = np.vstack([r[0] for r in res]) if res else np.zeros((0, horizon))
    return preds, int(sum(1 for r in res if not r[1]))


# --------------------------------------------------------------------------
# Evaluation + selection
# --------------------------------------------------------------------------
def _pivot(daily: pd.DataFrame, value: str) -> pd.DataFrame:
    return daily.pivot_table(index=SERIES_KEYS, columns="dt", values=value, aggfunc="last")


def evaluate_methods(daily: pd.DataFrame, cfg: PipelineConfig = PipelineConfig(), log=print) -> dict:
    """Backtest every configured method on the validation and test windows."""
    H = int(cfg.forecast_horizon)
    y = _pivot(daily, "sale_amount")
    n_dates = y.shape[1]
    need = 2 * H + int(cfg.forecast_min_train_days)
    if n_dates < need:
        raise ValueError(
            f"Forecast evaluation needs at least {need} dates (2x{H} held-out + {cfg.forecast_min_train_days} "
            f"training), found {n_dates}."
        )
    complete = y.iloc[:, -need:].notna().all(axis=1)
    elig = y[complete]
    excluded = int(len(y) - len(elig))
    if elig.empty:
        raise ValueError("No series has complete data over the evaluation window.")
    if len(elig) > cfg.forecast_eval_series:
        elig = elig.sample(n=cfg.forecast_eval_series, random_state=cfg.random_state)
    stock = _pivot(daily, "stockout_flag").reindex(index=elig.index, columns=y.columns)
    dates = list(y.columns)
    arr = elig.to_numpy(dtype=float)
    stk = stock.to_numpy(dtype=float)
    windows = {"validation": (n_dates - 2 * H, n_dates - H), "test": (n_dates - H, n_dates)}

    metrics: Dict[str, Dict[str, dict]] = {w: {} for w in windows}
    fallbacks: Dict[str, int] = {m: 0 for m in cfg.forecast_methods}
    for wname, (a, b) in windows.items():
        actual = arr[:, a:b]
        non_stock = stk[:, a:b] == 0
        hists = [row[:a] for row in arr]
        for method in cfg.forecast_methods:
            log(f"  forecasting [{wname}] with {method} on {len(hists)} series ...")
            pred, nfail = _batch(method, hists, H, cfg.n_jobs)
            fallbacks[method] += nfail
            m = forecast_metrics(actual, pred)
            m2 = forecast_metrics(actual, pred, mask=non_stock)
            m["mae_non_stockout_days"] = m2["mae"]
            m["wmape_non_stockout_days"] = m2["wmape"]
            metrics[wname][method] = m

    best = min(cfg.forecast_methods, key=lambda k: metrics["validation"][k]["mae"])
    test_dates = {pd.Timestamp(d).normalize() for d in dates[n_dates - H : n_dates]}
    if "split_source" in daily.columns and (daily["split_source"] == "eval").any():
        eval_dates = set(pd.to_datetime(daily.loc[daily["split_source"] == "eval", "dt"]).dt.normalize())
        aligned: Optional[bool] = test_dates == eval_dates
    else:
        aligned = None  # no official evaluation file information available
    return {
        "test_window_is_official_eval": aligned,
        "horizon_days": H,
        "windows": {
            k: [str(pd.Timestamp(dates[a]).date()), str(pd.Timestamp(dates[b - 1]).date())]
            for k, (a, b) in windows.items()
        },
        "n_series_evaluated": int(len(elig)),
        "n_series_excluded_incomplete": excluded,
        "metrics": metrics,
        "best_method": best,
        "selection_rule": "lowest validation MAE (test window never used for selection)",
        "fallback_counts": fallbacks,
        "methods": list(cfg.forecast_methods),
        "notes": "sale_amount is censored on stockout days; see *_non_stockout_days metrics.",
    }


# --------------------------------------------------------------------------
# Producing forecasts
# --------------------------------------------------------------------------
def forecast_all(daily: pd.DataFrame, method: str, cfg: PipelineConfig = PipelineConfig(), log=print) -> pd.DataFrame:
    """Forecast the next ``forecast_horizon`` days for every series up to the last date.

    The ``forecast_max_primary_series`` highest-volume series use ``method``; the
    rest use the cheap moving average (recorded in the ``method`` column).
    """
    H = int(cfg.forecast_horizon)
    last_date = daily["dt"].max()
    d = daily.sort_values(SERIES_KEYS + ["dt"])
    totals = d.groupby(SERIES_KEYS)["sale_amount"].sum().sort_values(ascending=False)
    ends = d.groupby(SERIES_KEYS)["dt"].max()
    keys = [k for k in totals.index if ends.loc[k] == last_date]
    hist = {k: g.to_numpy(dtype=float) for k, g in d.groupby(SERIES_KEYS)["sale_amount"]}
    primary = keys[: cfg.forecast_max_primary_series]
    rest = keys[cfg.forecast_max_primary_series :]
    out_rows = []
    future = pd.date_range(last_date + pd.Timedelta(days=1), periods=H, freq="D")
    for label, subset, m in (("primary", primary, method), ("secondary", rest, "moving_average")):
        if not subset:
            continue
        log(f"  forecasting {len(subset)} series with {m} ...")
        preds, _ = _batch(m, [hist[k] for k in subset], H, cfg.n_jobs)
        for k, p in zip(subset, preds):
            for step, (dt, v) in enumerate(zip(future, p), start=1):
                out_rows.append(
                    {"store_id": k[0], "product_id": k[1], "date": dt, "step": step, "forecast": float(v), "method": m}
                )
    return pd.DataFrame(out_rows)


def forecast_one(
    history: Iterable[float],
    last_date: pd.Timestamp,
    methods: Iterable[str],
    horizon: int,
) -> pd.DataFrame:
    """Forecast one series with several methods (used live by the dashboard)."""
    future = pd.date_range(pd.Timestamp(last_date) + pd.Timedelta(days=1), periods=int(horizon), freq="D")
    frames = []
    for m in methods:
        fc, ok = forecast_series(m, history, int(horizon))
        frames.append(pd.DataFrame({"date": future, "forecast": fc, "method": m, "fallback": not ok}))
    return pd.concat(frames, ignore_index=True)


def backtest_one(
    history: np.ndarray, dates: pd.DatetimeIndex, methods: Iterable[str], horizon: int
) -> Optional[pd.DataFrame]:
    """Hold out the last ``horizon`` days of one series and forecast them."""
    history = np.asarray(history, dtype=float)
    if len(history) < horizon + 14:
        return None
    train, actual = history[:-horizon], history[-horizon:]
    rows = []
    for m in methods:
        fc, ok = forecast_series(m, train, horizon)
        for d, a, f in zip(dates[-horizon:], actual, fc):
            rows.append({"date": d, "actual": a, "forecast": f, "method": m, "fallback": not ok})
    return pd.DataFrame(rows)
