"""SmartShelf - Streamlit entry point.  Run with:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from dashboard import (  # noqa: E402
    data_explorer, forecasting, model_performance, overview, product_analysis, restocking, stockout,
)
from dashboard.common import load_artifacts, setup_page  # noqa: E402

PAGES = {
    "Executive Overview": overview.render,
    "Product Analysis": product_analysis.render,
    "Demand Forecasting": forecasting.render,
    "Stockout Risk": stockout.render,
    "Intelligent Restocking": restocking.render,
    "Model Performance": model_performance.render,
    "Data Explorer": data_explorer.render,
}


def main() -> None:
    setup_page()
    with st.sidebar:
        st.markdown("## SmartShelf")
        st.caption("Predictive stockout forecasting and intelligent restocking")
        page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    art = load_artifacts()
    if art is None:
        return
    with st.sidebar:
        st.divider()
        st.caption(f"Data: {art['meta']['data_source']}")
        st.caption(f"As of {art['meta']['as_of_date']} - {art['meta']['n_series']:,} series")
        if art["meta"].get("synthetic"):
            st.error("Synthetic development data")
    try:
        PAGES[page](art)
    except Exception as exc:  # show a readable error instead of a raw traceback wall
        st.error(f"This page could not be rendered: {exc}")
        with st.expander("Technical details"):
            st.exception(exc)


main()
