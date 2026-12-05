"""Page 4 - Stockout risk analysis."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.common import BLUE, ORANGE, RISK_COLORS, header, kpi_row, note, pct, plot, series_label, show_df, synthetic_banner
from src.analysis import eda
from src.prediction.stockout_model import explain_row


def render(art: dict) -> None:
    header("Stockout risk analysis", "Logistic Regression probability of at least one out-of-stock hour on the next day")
    synthetic_banner(art)
    sc = art["scoring"].copy()
    thr = art["metrics"]["stockout"]["threshold"]

    f1, f2, f3 = st.columns([2, 2, 2])
    levels = f1.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium"])
    min_p = f2.slider("Minimum probability", 0.0, 1.0, 0.0, 0.05)
    cities = sorted(sc["city_id"].unique().tolist())
    sel_cities = f3.multiselect("City", cities, default=cities)
    view = sc[sc["risk_category"].isin(levels) & (sc["stockout_proba"] >= min_p) & sc["city_id"].isin(sel_cities)]

    kpi_row(
        [
            ("Series scored", f"{len(sc):,}", f"as of {art['meta']['as_of_date']}", "info"),
            ("High risk", f"{int((sc['risk_category'] == 'High').sum()):,}", f"probability >= {thr:.2f}", "bad"),
            ("Medium risk", f"{int((sc['risk_category'] == 'Medium').sum()):,}", f"probability >= {thr * art['metrics']['stockout'].get('risk_medium_factor', 0.5):.2f}", "warn"),
            ("Low risk", f"{int((sc['risk_category'] == 'Low').sum()):,}", "below the medium cut-off", "good"),
            ("Shown after filters", f"{len(view):,}", "", "info"),
        ]
    )
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=sc["stockout_proba"], nbinsx=25, marker_color=BLUE))
        fig.add_vline(x=thr, line_dash="dash", line_color="#e34948", annotation_text="High-risk threshold")
        fig.update_xaxes(title_text="Predicted stockout probability", range=[0, 1])
        fig.update_yaxes(title_text="Series")
        fig.update_layout(hovermode="closest")
        plot(eda.style(fig, 320, "Risk distribution"), key="so_hist")
    with c2:
        counts = sc.groupby("risk_category").size().reindex(["High", "Medium", "Low"]).fillna(0)
        fig2 = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=[RISK_COLORS[k] for k in counts.index]))
        fig2.update_layout(hovermode="closest")
        plot(eda.style(fig2, 320, "Series by risk category"), key="so_cat")

    st.subheader("Highest-risk series")
    cols = ["store_id", "product_id", "stockout_proba", "risk_category", "stockout_rate_7d", "stockout_hours_today", "sales_mean_7d"]
    ranked = view.sort_values("stockout_proba", ascending=False)[cols].head(100)
    show_df(
        ranked,
        column_config={
            "stockout_proba": st.column_config.ProgressColumn("Stockout prob.", min_value=0.0, max_value=1.0, format="percent"),
            "stockout_rate_7d": st.column_config.NumberColumn("Stockout rate 7d", format="percent"),
            "stockout_hours_today": st.column_config.NumberColumn("Out-of-stock hrs today"),
            "sales_mean_7d": st.column_config.NumberColumn("Avg sales 7d", format="%.2f"),
        },
    )

    st.subheader("Why is this series at risk?")
    if view.empty:
        st.info("No series match the filters.")
        return
    options = [(int(r.store_id), int(r.product_id)) for r in ranked.itertuples()]
    sel = st.selectbox("Series", options, format_func=lambda k: series_label(*k), key="so_series")
    row = sc[(sc["store_id"] == sel[0]) & (sc["product_id"] == sel[1])].iloc[[0]]
    p = float(row["stockout_proba"].iloc[0])
    kpi_row(
        [
            ("Stockout probability", pct(p), f"threshold {thr:.2f}", "bad" if row["risk_category"].iloc[0] == "High" else "warn"),
            ("Risk category", str(row["risk_category"].iloc[0]), "", "info"),
            ("Predicted stockout", "Yes" if int(row["predicted_stockout"].iloc[0]) else "No", "p >= threshold", "info"),
        ]
    )
    contrib = explain_row(art["stockout"], row, top=8).iloc[::-1]
    colors = [ORANGE if v > 0 else BLUE for v in contrib["contribution"]]
    fig3 = go.Figure(go.Bar(y=contrib["feature"], x=contrib["contribution"], orientation="h", marker_color=colors))
    fig3.update_xaxes(title_text="Contribution to log-odds (orange raises risk, blue lowers it)")
    fig3.update_layout(hovermode="closest")
    plot(eda.style(fig3, 340, "Top contributing features"), key="so_contrib")
    note("Contribution = model coefficient x standardised feature value; positive values push the probability up.")
