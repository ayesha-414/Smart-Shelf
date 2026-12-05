"""Exploratory data analysis: tables, Plotly figures and computed findings.

All figures take the processed daily table (and the hourly profile) and return
Plotly figures, so the same code feeds the dashboard and ``scripts/export_eda.py``.
No dual-axis charts: measures with different scales get their own panel.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import SERIES_KEYS

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#8a8a85"
RISK_COLORS = {"Low": "#1baf7a", "Medium": "#eda100", "High": "#e34948"}
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        title=dict(text=title, x=0.0, font=dict(size=15)) if title else None,
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


# ---------------------------------------------------------------- tables
def daily_totals(daily: pd.DataFrame) -> pd.DataFrame:
    g = daily.groupby("dt").agg(total_sales=("sale_amount", "sum"), stockout_rate=("stockout_flag", "mean"))
    return g.reset_index()


def dow_profile(daily: pd.DataFrame) -> pd.DataFrame:
    """Sales index by weekday: each series' sales divided by its own mean."""
    d = daily[SERIES_KEYS + ["dow", "sale_amount", "stockout_flag"]].copy()
    mean = d.groupby(SERIES_KEYS)["sale_amount"].transform("mean")
    d["sales_index"] = np.where(mean > 0, d["sale_amount"] / mean.where(mean > 0, 1), np.nan)
    out = d.groupby("dow").agg(sales_index=("sales_index", "mean"), stockout_rate=("stockout_flag", "mean"))
    out = out.reset_index()
    out["weekday"] = out["dow"].map(dict(enumerate(DOW_NAMES)))
    return out


def promo_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Sales index and stockout rate by discount band and activity flag."""
    d = daily[SERIES_KEYS + ["discount", "activity_flag", "holiday_flag", "sale_amount", "stockout_flag"]].copy()
    mean = d.groupby(SERIES_KEYS)["sale_amount"].transform("mean")
    d["sales_index"] = np.where(mean > 0, d["sale_amount"] / mean.where(mean > 0, 1), np.nan)
    d["discount_band"] = pd.cut(
        d["discount"], bins=[-np.inf, 0.899999, 0.999999, np.inf], labels=["10%+ off", "<10% off", "No discount"]
    )
    rows = []
    for col, label in (("discount_band", "Discount"), ("activity_flag", "Activity flag"), ("holiday_flag", "Holiday flag")):
        for k, g in d.groupby(col, observed=True):
            rows.append(
                {
                    "factor": label,
                    "group": str(k),
                    "rows": int(len(g)),
                    "sales_index": float(g["sales_index"].mean()),
                    "stockout_rate": float(g["stockout_flag"].mean()),
                }
            )
    return pd.DataFrame(rows)


def product_summary(daily: pd.DataFrame) -> pd.DataFrame:
    return (
        daily.groupby(["product_id"])
        .agg(total_sales=("sale_amount", "sum"), stockout_rate=("stockout_flag", "mean"), series=("series_id", "nunique"))
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )


def store_summary(daily: pd.DataFrame) -> pd.DataFrame:
    return (
        daily.groupby(["store_id"])
        .agg(total_sales=("sale_amount", "sum"), stockout_rate=("stockout_flag", "mean"), series=("series_id", "nunique"))
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )


# ---------------------------------------------------------------- figures
def fig_daily_trend(daily: pd.DataFrame) -> go.Figure:
    t = daily_totals(daily)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=t["dt"], y=t["total_sales"], name="Total sales", line=dict(color=BLUE, width=2)), 1, 1)
    fig.add_trace(
        go.Scatter(x=t["dt"], y=t["stockout_rate"], name="Stockout-day rate", line=dict(color=ORANGE, width=2)), 2, 1
    )
    fig.update_yaxes(title_text="Sales (normalised)", row=1, col=1)
    fig.update_yaxes(title_text="Share stocked out", tickformat=".0%", row=2, col=1)
    return style(fig, 420)


def fig_dow(daily: pd.DataFrame) -> go.Figure:
    p = dow_profile(daily)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sales index (1.0 = series average)", "Stockout-day rate"))
    fig.add_trace(go.Bar(x=p["weekday"], y=p["sales_index"], marker_color=BLUE, name="Sales index"), 1, 1)
    fig.add_trace(go.Bar(x=p["weekday"], y=p["stockout_rate"], marker_color=ORANGE, name="Stockout rate"), 1, 2)
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_layout(showlegend=False)
    return style(fig, 340)


def fig_hourly(hourly: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.55, 0.45])
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["mean_sales"], marker_color=BLUE, name="Mean sales"), 1, 1)
    fig.add_trace(
        go.Scatter(x=hourly["hour"], y=hourly["stockout_rate"], mode="lines+markers", line=dict(color=ORANGE, width=2),
                   name="Out-of-stock rate"), 2, 1,
    )
    fig.update_yaxes(title_text="Mean sales / hour", row=1, col=1)
    fig.update_yaxes(title_text="Out of stock", tickformat=".0%", row=2, col=1)
    fig.update_xaxes(title_text="Hour of day", dtick=2, row=2, col=1)
    fig.update_layout(showlegend=False)
    return style(fig, 420)


def fig_stockout_hours(daily: pd.DataFrame) -> go.Figure:
    c = daily["stock_hour6_22_cnt"].value_counts().sort_index()
    fig = go.Figure(go.Bar(x=c.index, y=c.values, marker_color=ORANGE))
    fig.update_xaxes(title_text="Out-of-stock hours between 06:00 and 22:00", dtick=1)
    fig.update_yaxes(title_text="Series-days")
    fig.update_layout(hovermode="closest")
    return style(fig, 320)


def fig_promo(daily: pd.DataFrame) -> go.Figure:
    t = promo_table(daily)
    t["label"] = t["factor"] + ": " + t["group"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sales index", "Stockout-day rate"), horizontal_spacing=0.18)
    fig.add_trace(go.Bar(y=t["label"], x=t["sales_index"], orientation="h", marker_color=BLUE), 1, 1)
    fig.add_trace(go.Bar(y=t["label"], x=t["stockout_rate"], orientation="h", marker_color=ORANGE), 1, 2)
    fig.update_xaxes(tickformat=".0%", row=1, col=2)
    fig.update_layout(showlegend=False, hovermode="closest")
    return style(fig, 380)


def fig_top_bottom(summary: pd.DataFrame, key: str, n: int = 10, top: bool = True, label: str = "") -> go.Figure:
    s = summary.head(n) if top else summary.tail(n).iloc[::-1]
    fig = go.Figure(go.Bar(y=s[key].astype(str), x=s["total_sales"], orientation="h", marker_color=BLUE if top else GREY))
    fig.update_yaxes(autorange="reversed", title_text=label or key)
    fig.update_xaxes(title_text="Total sales (normalised)")
    fig.update_layout(hovermode="closest")
    return style(fig, 340)


# ---------------------------------------------------------------- findings
def eda_findings(daily: pd.DataFrame, hourly: pd.DataFrame) -> List[str]:
    """Plain-language findings computed from the data (never hard-coded numbers)."""
    out: List[str] = []
    rate = daily["stockout_flag"].mean()
    out.append(f"{rate:.1%} of series-days had at least one out-of-stock hour between 06:00 and 22:00.")
    dp = dow_profile(daily)
    hi, lo = dp.loc[dp["sales_index"].idxmax()], dp.loc[dp["sales_index"].idxmin()]
    out.append(
        f"Weekly pattern: {hi['weekday']} is the strongest sales day (index {hi['sales_index']:.2f}); "
        f"{lo['weekday']} the weakest ({lo['sales_index']:.2f})."
    )
    if len(hourly) == 24 and hourly["mean_sales"].notna().any():
        peak = int(hourly.loc[hourly["mean_sales"].idxmax(), "hour"])
        so_peak = int(hourly.loc[hourly["stockout_rate"].idxmax(), "hour"])
        tag = "" if bool(hourly["stockout_rate_encoding_verified"].iloc[0]) else " (stock-status encoding unverified)"
        out.append(f"Sales peak at hour {peak:02d}:00; the out-of-stock rate is highest at hour {so_peak:02d}:00{tag}.")
    ps = product_summary(daily)
    if len(ps) >= 4:
        top_share = ps.head(max(1, len(ps) // 10))["total_sales"].sum() / ps["total_sales"].sum()
        out.append(f"The top 10% of products generate {top_share:.0%} of sales (demand is concentrated).")
    pt = promo_table(daily)
    base = pt[(pt["factor"] == "Discount") & (pt["group"] == "No discount")]
    deep = pt[(pt["factor"] == "Discount") & (pt["group"] == "10%+ off")]
    if len(base) and len(deep):
        out.append(
            f"Deep discounts (10%+ off): sales index {deep['sales_index'].iloc[0]:.2f} vs "
            f"{base['sales_index'].iloc[0]:.2f} without discount; stockout rate "
            f"{deep['stockout_rate'].iloc[0]:.1%} vs {base['stockout_rate'].iloc[0]:.1%}."
        )
    out.append(
        "Sales are censored on stockout days (sales stop when stock runs out), so observed sales "
        "understate true demand wherever the stockout rate is high."
    )
    return out
