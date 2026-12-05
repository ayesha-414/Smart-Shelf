"""Page 3 - Demand forecasting."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import BLUE, header, note, plot, series_label, series_selector, show_df, synthetic_banner
from src.analysis import eda
from src.forecasting.demand_model import METHOD_LABELS, METHODS, backtest_one, forecast_one

LINE_COLORS = ["#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#e34948"]


def _metrics_table(fe: dict) -> pd.DataFrame:
    rows = []
    for m in fe["methods"]:
        v, t = fe["metrics"]["validation"][m], fe["metrics"]["test"][m]
        rows.append(
            {
                "Method": METHOD_LABELS.get(m, m),
                "Val MAE": v["mae"], "Val RMSE": v["rmse"], "Val wMAPE": v["wmape"],
                "Test MAE": t["mae"], "Test RMSE": t["rmse"], "Test wMAPE": t["wmape"],
                "Test MAE (non-stockout days)": t["mae_non_stockout_days"],
                "Selected": "yes" if m == fe["best_method"] else "",
            }
        )
    return pd.DataFrame(rows)


def render(art: dict) -> None:
    header("Demand forecasting", "Daily demand forecasts per store-product series")
    synthetic_banner(art)
    fe = art["metrics"]["forecasting"]
    store, product, h = series_selector(art, "forecast")
    if h.empty:
        st.warning("No history for this series.")
        return

    c1, c2 = st.columns([1, 2])
    with c1:
        horizon = st.slider("Forecast horizon (days)", 1, 14, int(fe["horizon_days"]))
    with c2:
        default = [fe["best_method"]] + (["seasonal_naive"] if fe["best_method"] != "seasonal_naive" else ["naive"])
        chosen = st.multiselect(
            "Methods to compare", list(METHODS), default=default, format_func=lambda m: METHOD_LABELS.get(m, m)
        )
    if not chosen:
        st.info("Select at least one forecasting method.")
        return

    hist = h["sale_amount"].to_numpy(dtype=float)
    last_date = h["dt"].max()
    fc = forecast_one(hist, last_date, chosen, horizon)

    st.subheader(f"{series_label(store, product)} - next {horizon} days")
    fig = go.Figure()
    recent = h.tail(60)
    fig.add_trace(go.Scatter(x=recent["dt"], y=recent["sale_amount"], name="History", line=dict(color=BLUE, width=2)))
    for i, m in enumerate(chosen):
        f = fc[fc["method"] == m]
        x = [last_date] + list(f["date"])
        y = [hist[-1]] + list(f["forecast"])
        fig.add_trace(go.Scatter(x=x, y=y, name=METHOD_LABELS.get(m, m), line=dict(color=LINE_COLORS[i % 6], width=2.5, dash="dash")))
    fig.update_yaxes(title_text="Daily sales (normalised)")
    plot(eda.style(fig, 400), key="fc_main")
    if fc["fallback"].any():
        note("For at least one method the model could not be fitted for this series; a naive forecast is shown instead.", warn=True)

    st.subheader("Forecast values")
    table = fc.pivot(index="date", columns="method", values="forecast").rename(columns=METHOD_LABELS)
    table.index = table.index.date
    show_df(table.round(3).reset_index().rename(columns={"index": "date"}))
    st.download_button("Download forecast (CSV)", fc.to_csv(index=False).encode(), "forecast.csv", "text/csv")

    st.subheader("Backtest - last days held out")
    bt_h = min(horizon, 7)
    bt = backtest_one(hist, pd.DatetimeIndex(h["dt"]), chosen, bt_h)
    if bt is None:
        st.info("Not enough history for a backtest on this series.")
    else:
        fig2 = go.Figure()
        a = bt[bt["method"] == chosen[0]]
        fig2.add_trace(go.Scatter(x=a["date"], y=a["actual"], name="Actual", mode="lines+markers", line=dict(color=BLUE, width=2.5)))
        rows = []
        for i, m in enumerate(chosen):
            b = bt[bt["method"] == m]
            fig2.add_trace(go.Scatter(x=b["date"], y=b["forecast"], name=METHOD_LABELS.get(m, m), line=dict(color=LINE_COLORS[i % 6], dash="dash", width=2)))
            rows.append({"Method": METHOD_LABELS.get(m, m), "MAE": (b["forecast"] - b["actual"]).abs().mean()})
        plot(eda.style(fig2, 320), key="fc_bt")
        show_df(pd.DataFrame(rows).round(3))
        st.caption("Single-series backtest for illustration. Use the global evaluation below for model selection.")

    st.subheader("Forecast evaluation across series")
    st.caption(
        f"{fe['n_series_evaluated']} series, validation window {fe['windows']['validation'][0]} to {fe['windows']['validation'][1]}, "
        f"test window {fe['windows']['test'][0]} to {fe['windows']['test'][1]}. Selection rule: {fe['selection_rule']}."
    )
    show_df(_metrics_table(fe).round(4))
    note(
        f"Selected method: <b>{METHOD_LABELS.get(fe['best_method'], fe['best_method'])}</b>. "
        "wMAPE = total absolute error / total actual sales. Sales are censored on stockout days, so errors on "
        "non-stockout days are the cleaner accuracy measure."
    )
