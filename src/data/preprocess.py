"""Cleaning, validation and quality reporting for FreshRetailNet-50K.

Design rules
------------
* Nothing is invented: rows that cannot be used (missing keys, date, label or
  sales) are dropped and *counted*; imputed values are limited to weather
  covariates / discount / flags and *counted*.
* Derived columns are listed in ``DERIVED_COLUMNS`` so the dashboard can show
  which fields are observed and which are computed.
* The meaning of ``hours_stock_status`` is **verified against the observed**
  ``stock_hour6_22_cnt`` instead of being assumed (see
  :func:`detect_stockout_encoding`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import REQUIRED_COLUMNS, SERIES_KEYS, Paths
from src.data.load_data import SchemaError

N_HOURS = 24
WEATHER_COLS = ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
FLOAT_COLS = ["sale_amount", "discount"] + WEATHER_COLS
INT_COLS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "stock_hour6_22_cnt",
    "holiday_flag",
    "activity_flag",
]
ARRAY_COLS = ["hours_sale", "hours_stock_status"]
DERIVED_COLUMNS = ["stockout_flag", "dow", "series_id", "split_source"]


@dataclass
class PreprocessResult:
    daily: pd.DataFrame
    hourly_profile: pd.DataFrame
    quality: dict


def validate_schema(df: pd.DataFrame, required: List[str] = REQUIRED_COLUMNS) -> None:
    """Raise :class:`SchemaError` listing every missing expected column."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(
            f"Input data is missing expected FreshRetailNet-50K columns: {missing}. "
            f"Columns found: {list(df.columns)}"
        )


def hours_matrix(series: pd.Series, n_hours: int = N_HOURS) -> np.ndarray:
    """Convert a column of per-day hourly sequences into an (n_rows, 24) array.

    Rows whose sequence is missing or not exactly ``n_hours`` long become NaN.
    """
    out = np.full((len(series), n_hours), np.nan, dtype=float)
    for i, v in enumerate(series.to_numpy()):
        if v is None:
            continue
        try:
            arr = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 1 and arr.shape[0] == n_hours:
            out[i] = arr
    return out


def detect_stockout_encoding(counts: np.ndarray, stock_mat: np.ndarray) -> dict:
    """Find which reading of ``hours_stock_status`` reproduces ``stock_hour6_22_cnt``.

    The dataset card documents ``stock_hour6_22_cnt`` as "number of out-of-stock
    hours between 6:00 and 22:00" but does not spell out the value used for
    "out of stock" inside ``hours_stock_status`` or whether hour 22 is included.
    We test the candidate readings against the observed counts and keep the best
    one; ``verified`` is True only if it agrees on >= 95 % of rows.
    """
    valid = ~np.isnan(stock_mat).any(axis=1) & ~np.isnan(counts)
    if valid.sum() == 0:
        return {"verified": False, "reason": "no rows with a complete hourly stock-status array", "candidates": []}
    m = stock_mat[valid]
    c = counts[valid]
    candidates = []
    for a, b in [(6, 22), (6, 23)]:
        for out_value in (1, 0):
            implied = (m[:, a:b] == out_value).sum(axis=1)
            candidates.append(
                {
                    "hours": f"{a}..{b - 1}",
                    "slice": [a, b],
                    "out_of_stock_value": out_value,
                    "match_rate": float((implied == c).mean()),
                }
            )
    best = max(candidates, key=lambda d: d["match_rate"])
    return {
        "verified": bool(best["match_rate"] >= 0.95),
        "best": best,
        "rows_checked": int(valid.sum()),
        "candidates": candidates,
    }


def _impute_weather(df: pd.DataFrame, counts: Dict[str, int]) -> None:
    for c in WEATHER_COLS:
        n = int(df[c].isna().sum())
        if n:
            counts[c] = n
            df[c] = df[c].fillna(df.groupby(["city_id", "dt"])[c].transform("median"))
            df[c] = df[c].fillna(df[c].median())


def preprocess(raw: pd.DataFrame) -> PreprocessResult:
    """Validate and clean the raw sample; build the daily table and hourly profile."""
    validate_schema(raw)
    q: dict = {"rows_in": int(len(raw))}
    df = raw.copy()

    # ---- types ---------------------------------------------------------
    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    for c in FLOAT_COLS + INT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    q["null_counts_raw"] = {c: int(df[c].isna().sum()) for c in ["dt"] + FLOAT_COLS + INT_COLS}

    # ---- rows we cannot use -------------------------------------------
    must_have = ["dt", "store_id", "product_id", "stock_hour6_22_cnt"]
    ok = df[must_have].notna().all(axis=1)
    q["rows_dropped_missing_key_date_or_label"] = int((~ok).sum())
    df = df[ok]

    neg = df["sale_amount"] < 0
    q["negative_sale_amount_rows"] = int(neg.sum())
    df.loc[neg, "sale_amount"] = np.nan
    miss_sales = df["sale_amount"].isna()
    q["rows_dropped_missing_or_negative_sales"] = int(miss_sales.sum())
    df = df[~miss_sales]

    dup = df.duplicated(SERIES_KEYS + ["dt"], keep="last")
    q["duplicate_rows_removed"] = int(dup.sum())
    df = df[~dup].copy()

    # ---- documented imputations (counted) -----------------------------
    imputed: Dict[str, int] = {}
    _impute_weather(df, imputed)
    if df["discount"].isna().any():
        imputed["discount"] = int(df["discount"].isna().sum())
        df["discount"] = df["discount"].fillna(1.0)  # 1.0 == no discount (dataset convention)
    for c in ("holiday_flag", "activity_flag"):
        if df[c].isna().any():
            imputed[c] = int(df[c].isna().sum())
            df[c] = df[c].fillna(0)
    q["imputed_values"] = imputed
    for c in INT_COLS:
        df[c] = df[c].astype("int64")

    # ---- hourly arrays: validate, verify encoding ----------------------
    sale_mat = hours_matrix(df["hours_sale"])
    stock_mat = hours_matrix(df["hours_stock_status"])
    q["rows_invalid_hours_sale"] = int(np.isnan(sale_mat).any(axis=1).sum())
    q["rows_invalid_hours_stock_status"] = int(np.isnan(stock_mat).any(axis=1).sum())
    enc = detect_stockout_encoding(df["stock_hour6_22_cnt"].to_numpy(dtype=float), stock_mat)
    q["stockout_encoding_check"] = enc

    with np.errstate(invalid="ignore"):
        hs = np.nansum(sale_mat, axis=1)
        has_arr = ~np.isnan(sale_mat).any(axis=1)
        denom = np.maximum(df["sale_amount"].to_numpy(), 1e-9)
        rel = np.abs(hs - df["sale_amount"].to_numpy()) / denom
        q["hours_sale_matches_daily_sale_rate"] = (
            float((rel[has_arr] <= 0.01).mean()) if has_arr.any() else None
        )

    # ---- hourly profile (EDA) ------------------------------------------
    out_value = enc["best"]["out_of_stock_value"] if enc.get("best") else 1
    with np.errstate(invalid="ignore"):
        profile = pd.DataFrame(
            {
                "hour": np.arange(N_HOURS),
                "mean_sales": np.nanmean(np.where(np.isnan(sale_mat), np.nan, sale_mat), axis=0),
                "stockout_rate": np.nanmean(
                    np.where(np.isnan(stock_mat), np.nan, (stock_mat == out_value).astype(float)), axis=0
                ),
            }
        )
    profile["stockout_rate_encoding_verified"] = bool(enc.get("verified", False))

    # ---- daily table (arrays dropped) ----------------------------------
    daily = df.drop(columns=ARRAY_COLS).copy()
    if "split_source" not in daily.columns:
        daily["split_source"] = "unknown"
    daily["stockout_flag"] = (daily["stock_hour6_22_cnt"] > 0).astype("int8")
    daily["dow"] = daily["dt"].dt.dayofweek.astype("int8")
    daily["series_id"] = "S" + daily["store_id"].astype(str) + "_P" + daily["product_id"].astype(str)
    daily = daily.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True)

    # ---- outlier investigation (reported, never removed) ---------------
    qs = daily.groupby(SERIES_KEYS)["sale_amount"].quantile([0.25, 0.75]).unstack()
    qs.columns = ["q1", "q3"]
    m = daily[SERIES_KEYS + ["sale_amount"]].merge(qs.reset_index(), on=SERIES_KEYS)
    fence = m["q3"] + 3.0 * (m["q3"] - m["q1"])
    extreme = (m["sale_amount"] > fence) & (m["q3"] > m["q1"])
    q["extreme_sales_outlier_share"] = float(extreme.mean())
    q["extreme_sales_outlier_rule"] = "sale_amount > Q3 + 3*IQR within its own series (kept, not removed)"

    # ---- gaps -----------------------------------------------------------
    g = daily.groupby(SERIES_KEYS)["dt"].agg(["min", "max", "count"])
    span = (g["max"] - g["min"]).dt.days + 1
    missing_days = (span - g["count"]).clip(lower=0)
    q["series_with_date_gaps"] = int((missing_days > 0).sum())
    q["missing_series_days_total"] = int(missing_days.sum())

    # ---- summary ---------------------------------------------------------
    q.update(
        {
            "rows_out": int(len(daily)),
            "n_series": int(daily[SERIES_KEYS].drop_duplicates().shape[0]),
            "n_stores": int(daily["store_id"].nunique()),
            "n_products": int(daily["product_id"].nunique()),
            "n_cities": int(daily["city_id"].nunique()),
            "date_min": str(daily["dt"].min().date()),
            "date_max": str(daily["dt"].max().date()),
            "n_dates": int(daily["dt"].nunique()),
            "stockout_day_rate": float(daily["stockout_flag"].mean()),
            "mean_stockout_hours_6_22": float(daily["stock_hour6_22_cnt"].mean()),
            "zero_sales_day_share": float((daily["sale_amount"] == 0).mean()),
            "split_source_date_ranges": {
                str(k): [str(v["dt"].min().date()), str(v["dt"].max().date()), int(len(v))]
                for k, v in daily.groupby("split_source")
            },
            "observed_columns": [c for c in REQUIRED_COLUMNS if c not in ARRAY_COLS],
            "array_columns_summarised_only": ARRAY_COLS,
            "derived_columns": DERIVED_COLUMNS,
        }
    )
    return PreprocessResult(daily=daily, hourly_profile=profile, quality=q)


def save_processed(result: PreprocessResult, paths: Paths) -> None:
    """Persist the daily table, hourly profile and quality report."""
    paths.ensure()
    result.daily.to_parquet(paths.data_processed / "daily.parquet", index=False)
    result.hourly_profile.to_parquet(paths.data_processed / "hourly_profile.parquet", index=False)
    (paths.data_processed / "quality_report.json").write_text(
        json.dumps(result.quality, indent=2, default=str)
    )


def load_processed(paths: Paths) -> PreprocessResult:
    daily = pd.read_parquet(paths.data_processed / "daily.parquet")
    hourly = pd.read_parquet(paths.data_processed / "hourly_profile.parquet")
    q = json.loads((paths.data_processed / "quality_report.json").read_text())
    return PreprocessResult(daily=daily, hourly_profile=hourly, quality=q)
