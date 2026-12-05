"""Page 5 - Intelligent restocking."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.common import PRIORITY_COLORS, header, kpi_row, note, plot, show_df, synthetic_banner
from src.analysis import eda


def render(art: dict) -> None:
    header("Intelligent restocking", "Ranked recommendations from stockout probability, forecast demand and recent stockouts")
    synthetic_banner(art)
    recs = art["recs"]
    if recs.empty:
        st.info("No recommendations available.")
        return

    f1, f2 = st.columns([2, 2])
    levels = f1.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium"])
    stores = sorted(recs["store_id"].unique().tolist())
    sel_stores = f2.multiselect("Store", stores, default=stores)
    view = recs[recs["final_priority"].isin(levels) & recs["store_id"].isin(sel_stores)]

    counts = recs["final_priority"].value_counts()
    kpi_row(
        [
            ("High priority", f"{int(counts.get('High', 0)):,}", "restock first", "bad"),
            ("Medium priority", f"{int(counts.get('Medium', 0)):,}", "monitor and top up", "warn"),
            ("Low priority", f"{int(counts.get('Low', 0)):,}", "routine replenishment", "good"),
            ("Shown after filters", f"{len(view):,}", "", "info"),
        ]
    )
    st.write("")
    note(
        "The dataset contains no inventory on hand, supplier lead times or safety stock. 'Assumed need over lead time' = forecast daily demand x lead time x (1 + safety factor); it is NOT stock on hand. It uses the "
        f"user-configurable assumptions lead time = {recs['assumed_lead_time_days'].iloc[0]:g} days and safety factor = "
        f"{recs['assumed_safety_factor'].iloc[0]:g}, in normalised sales units. Change them in config/settings.py and re-run the pipeline."
    )

    st.subheader("Priority ranking")
    cols = ["rank", "store_id", "product_id", "final_priority", "priority_score", "stockout_proba", "forecast_demand",
            "assumed_lead_time_need_units", "action"]
    show_df(
        view[cols],
        column_config={
            "priority_score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
            "stockout_proba": st.column_config.ProgressColumn("Stockout prob.", min_value=0.0, max_value=1.0, format="percent"),
            "forecast_demand": st.column_config.NumberColumn("Forecast demand", format="%.1f"),
            "assumed_lead_time_need_units": st.column_config.NumberColumn("Assumed need over lead time (units)", format="%.1f"),
        },
    )
    st.download_button("Download recommendations (CSV)", view.to_csv(index=False).encode(), "recommendations.csv", "text/csv")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for lvl in ["High", "Medium", "Low"]:
            d = recs[recs["final_priority"] == lvl]
            fig.add_trace(go.Scatter(x=d["forecast_demand"], y=d["stockout_proba"], mode="markers", name=lvl,
                                     marker=dict(color=PRIORITY_COLORS[lvl], size=9, line=dict(color="white", width=1)),
                                     text=d["series_id"], hovertemplate="%{text}<br>demand %{x:.1f}<br>p %{y:.0%}<extra></extra>"))
        fig.update_xaxes(title_text="Forecast demand (normalised units)")
        fig.update_yaxes(title_text="Stockout probability", tickformat=".0%")
        fig.update_layout(hovermode="closest")
        plot(eda.style(fig, 360, "Risk versus demand"), key="rs_scatter")
    with c2:
        top = view.head(10).iloc[::-1]
        fig2 = go.Figure(go.Bar(y=top["series_id"], x=top["priority_score"], orientation="h",
                                marker_color=[PRIORITY_COLORS[p] for p in top["final_priority"]]))
        fig2.update_xaxes(title_text="Priority score")
        fig2.update_layout(hovermode="closest")
        plot(eda.style(fig2, 360, "Top 10 in current view"), key="rs_top")

    st.subheader("Reasons")
    for r in view.head(8).itertuples():
        st.markdown(f"**#{r.rank} Store {r.store_id} / Product {r.product_id}** ({r.final_priority}) - {r.reason}")
    with st.expander("How the score is built"):
        st.markdown(
            "- score = 0.60 x stockout probability + 0.20 x forecast-demand percentile + 0.20 x stockout rate over the last 7 days\n"
            "- rule priority: High if score >= 0.55, Medium if >= 0.30, else Low\n"
            "- the Decision Tree gives a second opinion; the final priority is the higher of the two (missing a stockout is the costly error)\n"
            "- weights and thresholds are heuristics set in config/settings.py, not learned from data"
        )
