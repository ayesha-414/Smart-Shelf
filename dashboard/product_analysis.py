"""Page 2 - Product analysis."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.common import BLUE, ORANGE, header, kpi_row, pct, plot, series_label, series_selector, show_df, synthetic_banner
from src.analysis import eda


def render(art: dict) -> None:
    header("Product analysis", "Sales history, demand patterns and the stored forecast for one store-product series")
    synthetic_banner(art)
    store, product, h = series_selector(art, "product")
    if h.empty:
        st.warning("No history for this series.")
        return

    kpi_row(
        [
            ("Mean daily sales", f"{h['sale_amount'].mean():.2f}", f"std {h['sale_amount'].std():.2f}", "info"),
            ("Stockout-day rate", pct(h["stockout_flag"].mean()), f"{int(h['stockout_flag'].sum())} of {len(h)} days", "bad"),
            ("Avg out-of-stock hours", f"{h['stock_hour6_22_cnt'].mean():.1f}", "per day, 06-22h", "warn"),
            ("Mean discount factor", f"{h['discount'].mean():.2f}", "1.00 = no discount", "good"),
            ("Days observed", f"{len(h)}", f"{h['dt'].min().date()} to {h['dt'].max().date()}", "info"),
        ]
    )
    st.write("")
    h = h.assign(ma7=h["sale_amount"].rolling(7, min_periods=1).mean())
    so = h[h["stockout_flag"] == 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["dt"], y=h["sale_amount"], name="Daily sales", mode="lines", line=dict(color=BLUE, width=1.6)))
    fig.add_trace(go.Scatter(x=h["dt"], y=h["ma7"], name="7-day average", line=dict(color="#52514e", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=so["dt"], y=so["sale_amount"], name="Stockout day", mode="markers",
                             marker=dict(color="#e34948", size=9, line=dict(color="white", width=1.5))))
    fc = art["forecasts"]
    f = fc[(fc["store_id"] == store) & (fc["product_id"] == product)]
    if len(f):
        fig.add_trace(go.Scatter(x=f["date"], y=f["forecast"], name=f"Forecast ({f['method'].iloc[0]})",
                                 line=dict(color=ORANGE, width=2.5, dash="dash")))
    st.subheader(series_label(store, product))
    plot(eda.style(fig, 380), key="pa_hist")
    st.caption("Red markers are days with at least one out-of-stock hour; sales on those days are censored (understate demand).")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Weekday pattern")
        g = h.groupby("dow").agg(sales=("sale_amount", "mean"), stockout=("stockout_flag", "mean")).reindex(range(7))
        fig2 = go.Figure(go.Bar(x=eda.DOW_NAMES, y=g["sales"], marker_color=BLUE))
        fig2.update_yaxes(title_text="Mean daily sales")
        fig2.update_layout(hovermode="closest")
        plot(eda.style(fig2, 300), key="pa_dow")
    with c2:
        st.subheader("Stockout hours per day")
        fig3 = go.Figure(go.Bar(x=h["dt"], y=h["stock_hour6_22_cnt"], marker_color=ORANGE))
        fig3.update_yaxes(title_text="Out-of-stock hours (06-22)")
        fig3.update_layout(hovermode="closest")
        plot(eda.style(fig3, 300), key="pa_hours")

    with st.expander("Recent daily records (observed columns)"):
        cols = ["dt", "sale_amount", "stock_hour6_22_cnt", "discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature"]
        show_df(h[cols].tail(21).sort_values("dt", ascending=False))
