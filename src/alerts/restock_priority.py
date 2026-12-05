"""Intelligent restocking recommendations (decision support).

The dataset does NOT contain inventory on hand, supplier lead times or safety
stock, so nothing here pretends to know them. The engine ranks series with a
transparent, configurable score built from observed / predicted quantities:

    score = w_p * P(stockout)  +  w_d * demand percentile  +  w_r * stockout rate (last 7 days)

* ``P(stockout)``       - Logistic Regression probability (predicted).
* ``demand percentile`` - rank of the 7-day forecast demand among all series.
* ``stockout rate 7d``  - share of the last 7 days with a stockout (observed).

Rule priority = High / Medium / Low from score thresholds. The Decision Tree
supplies a second opinion; the **final** priority is the higher of the two
(conservative: missing a stockout is the costly error).

``assumed_lead_time_need_units`` = average forecast daily demand x lead time x (1 + safety
factor): the stock that WOULD be needed to cover the assumed lead time. It is NOT stock on hand
(the dataset has none) and is not compared with any inventory. Lead time and safety factor are **user-configurable assumptions**, and
units are the dataset's *normalised* sales units, not real item counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import PRIORITY_LEVELS, SERIES_KEYS, PipelineConfig

ACTIONS = {
    2: "Restock first - expedite replenishment / raise next-day allocation",
    1: "Monitor and top up - schedule replenishment within the lead time",
    0: "No action - keep routine replenishment",
}


def _rule_class(score: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    return np.where(score >= cfg.score_high, 2, np.where(score >= cfg.score_medium, 1, 0))


def build_recommendations(
    scoring: pd.DataFrame,
    forecasts: pd.DataFrame,
    cfg: PipelineConfig = PipelineConfig(),
) -> pd.DataFrame:
    """Rank series by restocking priority.

    ``scoring`` needs: store_id, product_id, series_id, dt, stockout_proba,
    risk_category, stockout_rate_7d, sales_mean_7d, stockout_hours_today and
    (optionally) tree_priority. ``forecasts`` needs: store_id, product_id, forecast.
    """
    need = {
        "store_id", "product_id", "series_id", "dt", "stockout_proba", "risk_category",
        "stockout_rate_7d", "sales_mean_7d", "stockout_hours_today",
    }
    missing = need - set(scoring.columns)
    if missing:
        raise ValueError(f"scoring frame is missing columns: {sorted(missing)}")
    if not {"store_id", "product_id", "forecast"} <= set(forecasts.columns):
        raise ValueError("forecasts must contain store_id, product_id and forecast columns")

    fc = (
        forecasts.groupby(SERIES_KEYS)["forecast"]
        .agg(forecast_demand="sum", forecast_days="count")
        .reset_index()
    )
    df = scoring.merge(fc, on=SERIES_KEYS, how="left")
    # Series without a forecast fall back to their observed 7-day velocity (flagged).
    no_fc = df["forecast_demand"].isna()
    df["forecast_source"] = np.where(no_fc, "velocity_fallback", "model")
    df.loc[no_fc, "forecast_days"] = 7
    df.loc[no_fc, "forecast_demand"] = df.loc[no_fc, "sales_mean_7d"].fillna(0.0) * 7

    df["demand_percentile"] = df["forecast_demand"].rank(pct=True)
    w = np.array([cfg.weight_probability, cfg.weight_demand, cfg.weight_recent_stockouts], dtype=float)
    w = w / w.sum()
    df["priority_score"] = (
        w[0] * df["stockout_proba"] + w[1] * df["demand_percentile"] + w[2] * df["stockout_rate_7d"].fillna(0.0)
    )
    df["rule_priority"] = _rule_class(df["priority_score"].to_numpy(), cfg)
    tree = df["tree_priority"].fillna(0).astype(int) if "tree_priority" in df.columns else 0
    df["final_priority_idx"] = np.maximum(df["rule_priority"], tree)
    df["final_priority"] = df["final_priority_idx"].map(dict(enumerate(PRIORITY_LEVELS)))
    df["action"] = df["final_priority_idx"].map(ACTIONS)

    daily_fc = df["forecast_demand"] / df["forecast_days"].clip(lower=1)
    df["assumed_lead_time_need_units"] = daily_fc * cfg.lead_time_days * (1.0 + cfg.safety_factor)
    df["assumed_lead_time_days"] = cfg.lead_time_days
    df["assumed_safety_factor"] = cfg.safety_factor

    tree_name = (
        df["tree_priority"].fillna(0).astype(int).map(dict(enumerate(PRIORITY_LEVELS)))
        if "tree_priority" in df.columns
        else pd.Series("n/a", index=df.index)
    )
    df["reason"] = [
        (
            f"Stockout probability {p:.0%} ({r} risk); out of stock on {round(s * 7)} of last 7 days; "
            f"forecast demand above {pct:.0%} of series; tree class {t}; score {sc:.2f}"
        )
        for p, r, s, pct, t, sc in zip(
            df["stockout_proba"],
            df["risk_category"],
            df["stockout_rate_7d"].fillna(0.0),
            df["demand_percentile"],
            tree_name,
            df["priority_score"],
        )
    ]
    df = df.sort_values(["final_priority_idx", "priority_score"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    cols = [
        "rank", "store_id", "product_id", "series_id", "dt", "final_priority", "action", "priority_score",
        "stockout_proba", "risk_category", "rule_priority", "forecast_demand", "forecast_days", "forecast_source",
        "demand_percentile", "stockout_rate_7d", "sales_mean_7d", "assumed_lead_time_need_units",
        "assumed_lead_time_days", "assumed_safety_factor", "reason",
    ]
    if "tree_priority" in df.columns:
        cols.insert(cols.index("rule_priority") + 1, "tree_priority")
    return df[cols].rename(columns={"dt": "as_of_date", "sales_mean_7d": "velocity_7d"})
