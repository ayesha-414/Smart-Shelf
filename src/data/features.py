"""Feature engineering and chronological splitting for stockout prediction.

Prediction task (verified-label based)
--------------------------------------
For every store-product series and every day ``t`` the model predicts

    y_stockout(t) = 1  if the series has at least one out-of-stock hour
                       (06:00-22:00, ``stock_hour6_22_cnt > 0``) on any of the
                       next ``horizon_days`` days (t+1 ... t+h), else 0.

The label comes straight from the observed ``stock_hour6_22_cnt`` column - no
stockout events are invented. All features are computed from information
available at the **end of day t** (rolling windows end at t, lags look back).
The only look-ahead columns are *calendar facts about the target day* (its
weekday), which are known in advance.

Leakage controls
----------------
* rolling windows never include days after ``t``;
* the target is NaN unless the last day of the horizon is exactly ``h`` calendar
  days after ``t`` (so date gaps cannot silently shift the label);
* :func:`chronological_split` splits by date and removes an *embargo* of
  ``horizon_days`` days at the end of train and validation, so no training label
  is built from days that belong to the next split.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import SERIES_KEYS, PipelineConfig

FEATURE_COLUMNS = [
    # recent stockout behaviour (observed label history)
    "stockout_hours_today",
    "stockout_today",
    "stockout_rate_3d",
    "stockout_rate_7d",
    "stockout_rate_14d",
    "stockout_hours_mean_7d",
    "days_since_stockout",
    "stockout_rate_expanding",
    # sales behaviour (observed, censored on stockout days)
    "sale_today",
    "sales_lag1",
    "sales_mean_3d",
    "sales_mean_7d",
    "sales_mean_14d",
    "sales_std_7d",
    "sales_trend_3v14",
    # context (observed)
    "discount",
    "discount_change",
    "activity_flag",
    "holiday_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    # calendar facts about the target day (known in advance)
    "next_dow_sin",
    "next_dow_cos",
    "next_is_weekend",
]

ID_COLUMNS = [
    "store_id",
    "product_id",
    "series_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "dt",
    "split_source",
]
TARGET_COLUMNS = ["y_stockout", "y_next_hours", "y_priority", "has_target"]


def _roll(df: pd.DataFrame, col: str, window: int, how: str, min_periods: int = 1) -> pd.Series:
    """Per-series rolling statistic ending at the current row (index aligned)."""
    r = df.groupby(SERIES_KEYS, sort=False)[col].rolling(window, min_periods=min_periods)
    out = getattr(r, how)()
    return out.reset_index(level=list(range(len(SERIES_KEYS))), drop=True)


def priority_from_hours(hours: pd.Series | np.ndarray, high_hours: int) -> np.ndarray:
    """Derived priority class: 0 = no stockout hours, 1 = some, 2 = >= ``high_hours``."""
    h = np.asarray(hours, dtype=float)
    out = np.where(h >= high_hours, 2, np.where(h > 0, 1, 0)).astype(float)
    out[np.isnan(h)] = np.nan
    return out


def build_features(daily: pd.DataFrame, cfg: PipelineConfig = PipelineConfig()) -> pd.DataFrame:
    """Create leakage-safe features and future targets for every series-day."""
    needed = set(SERIES_KEYS + ["dt", "sale_amount", "stock_hour6_22_cnt", "stockout_flag", "discount"])
    missing = needed - set(daily.columns)
    if missing:
        raise ValueError(f"daily table lacks columns required for feature engineering: {sorted(missing)}")

    df = daily.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True).copy()
    g = df.groupby(SERIES_KEYS, sort=False)

    # ---- stockout history ------------------------------------------------
    df["stockout_hours_today"] = df["stock_hour6_22_cnt"].astype(float)
    df["stockout_today"] = df["stockout_flag"].astype(float)
    for w in (3, 7, 14):
        df[f"stockout_rate_{w}d"] = _roll(df, "stockout_flag", w, "mean")
    df["stockout_hours_mean_7d"] = _roll(df, "stock_hour6_22_cnt", 7, "mean")

    last_so = df["dt"].where(df["stockout_flag"] == 1)
    last_so = last_so.groupby([df["store_id"], df["product_id"]]).ffill()
    days_since = (df["dt"] - last_so).dt.days
    df["days_since_stockout"] = days_since.fillna(cfg.days_since_cap).clip(upper=cfg.days_since_cap)
    exp = g["stockout_flag"].expanding(min_periods=1).mean()
    df["stockout_rate_expanding"] = exp.reset_index(level=list(range(len(SERIES_KEYS))), drop=True)

    # ---- sales history ----------------------------------------------------
    df["sale_today"] = df["sale_amount"].astype(float)
    df["sales_lag1"] = g["sale_amount"].shift(1)
    df["sales_mean_3d"] = _roll(df, "sale_amount", 3, "mean")
    df["sales_mean_7d"] = _roll(df, "sale_amount", 7, "mean")
    df["sales_mean_14d"] = _roll(df, "sale_amount", 14, "mean")
    df["sales_std_7d"] = _roll(df, "sale_amount", 7, "std", min_periods=3)
    m3, m14 = df["sales_mean_3d"].to_numpy(), df["sales_mean_14d"].to_numpy()
    ratio = np.where(m14 > 0, m3 / np.where(m14 > 0, m14, 1.0), 1.0)
    df["sales_trend_3v14"] = np.clip(ratio, 0.0, 5.0)

    # ---- context ------------------------------------------------------------
    df["discount_change"] = df["discount"] - g["discount"].shift(1)

    # ---- calendar facts about the target day (dt + 1) ------------------------
    nxt = (df["dt"] + pd.Timedelta(days=1)).dt.dayofweek
    df["next_dow_sin"] = np.sin(2 * np.pi * nxt / 7)
    df["next_dow_cos"] = np.cos(2 * np.pi * nxt / 7)
    df["next_is_weekend"] = (nxt >= 5).astype(float)

    # ---- targets (future information, used only as labels) ---------------------
    h = int(cfg.horizon_days)
    flags = np.column_stack([g["stockout_flag"].shift(-k).to_numpy(dtype=float) for k in range(1, h + 1)])
    hours = np.column_stack([g["stock_hour6_22_cnt"].shift(-k).to_numpy(dtype=float) for k in range(1, h + 1)])
    contiguous = ((g["dt"].shift(-h) - df["dt"]).dt.days == h).to_numpy()
    y = flags.max(axis=1)  # NaN propagates: any missing future day -> no label
    yh = hours.max(axis=1)
    complete = ~np.isnan(flags).any(axis=1) & contiguous
    df["y_stockout"] = np.where(complete, y, np.nan)
    df["y_next_hours"] = np.where(complete, yh, np.nan)
    df["y_priority"] = priority_from_hours(df["y_next_hours"], cfg.severity_high_hours)
    df["has_target"] = complete

    cols = [c for c in ID_COLUMNS if c in df.columns] + FEATURE_COLUMNS + TARGET_COLUMNS
    return df[cols]


def _eval_start(feats: pd.DataFrame) -> Optional[pd.Timestamp]:
    """First date of the official evaluation file (``split_source == 'eval'``), if present."""
    if "split_source" not in feats.columns:
        return None
    ev = feats.loc[feats["split_source"] == "eval", "dt"]
    return None if ev.empty else pd.Timestamp(ev.min())


def chronological_split(
    feats: pd.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, object]]:
    """Split labelled rows chronologically: train < validation < test, with embargoes.

    Official mode (default, used whenever the data contains rows from the dataset's
    "eval" file).  With ``E`` = first official evaluation date and horizon ``h``:

    * test       : feature days ``t >= E - 1`` - every label window lies inside the official
                   evaluation period (for h=1 the label days are exactly E ... last date);
    * validation : the last ``val_days`` feature days with ``t <= E - 1 - h`` (labels end before E);
    * train      : feature days ``t <= first_val_day - 1 - h`` (embargo: no label window of a
                   training row reaches the validation period).
    Rows whose label window straddles a boundary are dropped, never reused.

    Fallback (no eval rows): proportional split by date with the same embargo idea.
    ``bounds`` lists, per split, [first feature day, last feature day, rows], plus ``mode``
    and ``test_label_days`` (the days whose stockout status is being predicted in the test set).
    """
    lab = feats[feats["has_target"]]
    h = int(cfg.horizon_days)
    day = pd.Timedelta(days=1)
    ev_start = _eval_start(feats) if cfg.use_official_eval_split else None

    if ev_start is not None:
        mode = "official_eval"
        test = lab[lab["dt"] >= ev_start - day]
        pre = lab[lab["dt"] <= ev_start - (h + 1) * day]
        pre_dates = pd.DatetimeIndex(np.sort(pre["dt"].unique()))
        if len(pre_dates) < 10:
            raise ValueError(f"Only {len(pre_dates)} labelled dates before the evaluation period; need at least 10.")
        n_val = int(min(cfg.val_days, max(len(pre_dates) // 3, 1)))
        val_dates = pre_dates[-n_val:]
        train_end = val_dates[0] - (h + 1) * day
        splits = {
            "train": pre[pre["dt"] <= train_end],
            "val": pre[pre["dt"].isin(val_dates)],
            "test": test,
        }
    else:
        mode = "proportional"
        dates = pd.DatetimeIndex(np.sort(lab["dt"].unique()))
        n = len(dates)
        if n < 10:
            raise ValueError(f"Need at least 10 labelled dates for a chronological split, found {n}.")
        i_tr = int(n * cfg.train_frac)
        i_va = int(n * (cfg.train_frac + cfg.val_frac))
        tr_dates = dates[: max(i_tr - h, 1)]
        va_dates = dates[i_tr : max(i_va - h, i_tr + 1)]
        te_dates = dates[i_va:]
        splits = {
            "train": lab[lab["dt"].isin(tr_dates)],
            "val": lab[lab["dt"].isin(va_dates)],
            "test": lab[lab["dt"].isin(te_dates)],
        }
    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"The {name} split is empty - not enough dates for the configured split.")
    bounds: Dict[str, object] = {"mode": mode}
    for k, v in splits.items():
        bounds[k] = [str(v["dt"].min().date()), str(v["dt"].max().date()), int(len(v))]
    t = splits["test"]
    bounds["test_label_days"] = [str((t["dt"].min() + day).date()), str((t["dt"].max() + h * day).date())]
    if ev_start is not None:
        bounds["official_eval_start"] = str(ev_start.date())
    return splits, bounds


def scoring_frame(feats: pd.DataFrame) -> pd.DataFrame:
    """Latest available day for every series (the 'as-of' day to score)."""
    last = feats["dt"].max()
    return feats[feats["dt"] == last].reset_index(drop=True)
