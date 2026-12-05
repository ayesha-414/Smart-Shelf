"""Page 1 - Executive overview."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.common import (
    PRIORITY_COLORS, RISK_COLORS, header, kpi_row, note, num, pct, plot, show_df, synthetic_banner,
)
from src.analysis import eda


def _count_bar(counts, colors, title):
    order = ["High", "Medium", "Low"]
    vals = [int(counts.get(k, 0)) for k in order]
    fig = go.Figure(go.Bar(x=order, y=vals, marker_color=[colors[k] for k in order], text=vals, textposition="outside"))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Series")
    return eda.style(fig, 300, title)


def render(art: dict) -> None:
    header("Executive overview", f"Inventory risk snapshot as of {art['meta']['as_of_date']}")
    synthetic_banner(art)
    recs, q = art["recs"], art["quality"]
    horizon = int(recs["forecast_days"].max()) if len(recs) else 0

    n_high_risk = int((recs["risk_category"] == "High").sum())
    n_restock = int((recs["final_priority"] == "High").sum())
    kpi_row(
        [
            ("Series analysed", f"{len(recs):,}", f"{q['n_stores']} stores - {q['n_products']} products", "info"),
            ("High stockout risk", f"{n_high_risk:,}", f"{pct(n_high_risk / max(len(recs), 1))} of series (next day)", "bad"),
            ("Need restocking first", f"{n_restock:,}", "final priority = High", "warn"),
            ("Forecast demand", f"{recs['forecast_demand'].sum():,.0f}", f"next {horizon} days, normalised units", "info"),
            ("Historical stockout rate", pct(q["stockout_day_rate"]), "share of series-days (06-22h)", "good"),
        ]
    )
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        plot(_count_bar(recs["risk_category"].value_counts(), RISK_COLORS, "Stockout risk (next day)"), key="ov_risk")
    with c2:
        plot(_count_bar(recs["final_priority"].value_counts(), PRIORITY_COLORS, "Restocking priority"), key="ov_prio")

    st.subheader("Total sales and stockout rate over time")
    plot(eda.fig_daily_trend(art["daily"]), key="ov_trend")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Top 10 series to restock")
        top = recs.head(10)[["rank", "store_id", "product_id", "final_priority", "stockout_proba", "forecast_demand", "action"]]
        show_df(
            top,
            column_config={
                "stockout_proba": st.column_config.ProgressColumn("Stockout prob.", min_value=0.0, max_value=1.0, format="percent"),
                "forecast_demand": st.column_config.NumberColumn("Forecast demand", format="%.1f"),
            },
        )
    with right:
        st.subheader("Key insights")
        for line in eda.eda_findings(art["daily"], art["hourly"])[:5]:
            st.markdown(f"- {line}")
        t = art["metrics"]["stockout"]["test"]
        st.markdown(
            f"- The stockout model (test set) catches **{pct(t['recall'])}** of next-day stockouts "
            f"with **{pct(t['precision'])}** precision (ROC-AUC {num(t['roc_auc'])})."
        )
    note("Quantities are the dataset's normalised sales units, not real item counts. Inventory on hand is not in the data.")
