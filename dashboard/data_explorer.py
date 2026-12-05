"""Page 7 - Data explorer and quality."""
from __future__ import annotations

import streamlit as st

from dashboard.common import header, kpi_row, note, pct, plot, show_df, synthetic_banner
from src.analysis import eda
from src.data.preprocess import DERIVED_COLUMNS


def render(art: dict) -> None:
    header("Data explorer", "Dataset preview, data quality and exploratory analysis")
    synthetic_banner(art)
    daily, q, meta = art["daily"], art["quality"], art["meta"]

    kpi_row(
        [
            ("Rows", f"{q['rows_out']:,}", f"{q['rows_in']:,} before cleaning", "info"),
            ("Series", f"{q['n_series']:,}", f"{q['n_stores']} stores - {q['n_products']} products", "info"),
            ("Date range", f"{q['n_dates']} days", f"{q['date_min']} to {q['date_max']}", "info"),
            ("Stockout-day rate", pct(q["stockout_day_rate"]), "", "warn"),
            ("Zero-sales days", pct(q["zero_sales_day_share"]), "", "good"),
        ]
    )
    st.write("")
    tab1, tab2, tab3 = st.tabs(["Explore data", "Data quality", "EDA charts"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        stores = sorted(daily["store_id"].unique().tolist())
        products = sorted(daily["product_id"].unique().tolist())
        s = c1.multiselect("Store", stores)
        p = c2.multiselect("Product", products)
        only_so = c3.checkbox("Only stockout days")
        d0, d1 = daily["dt"].min().date(), daily["dt"].max().date()
        dr = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
        view = daily
        if s:
            view = view[view["store_id"].isin(s)]
        if p:
            view = view[view["product_id"].isin(p)]
        if only_so:
            view = view[view["stockout_flag"] == 1]
        if isinstance(dr, tuple) and len(dr) == 2:
            view = view[(view["dt"].dt.date >= dr[0]) & (view["dt"].dt.date <= dr[1])]
        st.caption(f"{len(view):,} rows. Derived columns (computed here, not in the raw data): {', '.join(DERIVED_COLUMNS)}.")
        show_df(view.head(1000))
        st.download_button("Download filtered data (CSV)", view.head(200000).to_csv(index=False).encode(), "smartshelf_daily.csv", "text/csv")

    with tab2:
        enc = q["stockout_encoding_check"]
        if enc.get("verified"):
            b = enc["best"]
            note(
                f"hours_stock_status verified: counting value {b['out_of_stock_value']} in hours {b['hours']} reproduces "
                f"stock_hour6_22_cnt on {pct(b['match_rate'])} of {enc['rows_checked']:,} rows."
            )
        else:
            note("hours_stock_status encoding could NOT be verified against stock_hour6_22_cnt. Hourly stockout charts may be wrong.", warn=True)
        st.markdown(
            f"- Rows dropped (missing key/date/label): **{q['rows_dropped_missing_key_date_or_label']}**\n"
            f"- Rows dropped (missing or negative sales): **{q['rows_dropped_missing_or_negative_sales']}**\n"
            f"- Duplicate series-days removed: **{q['duplicate_rows_removed']}**\n"
            f"- Imputed values: **{q['imputed_values'] or 'none'}**\n"
            f"- Series with date gaps: **{q['series_with_date_gaps']}** ({q['missing_series_days_total']} missing series-days)\n"
            f"- Extreme sales outliers: **{pct(q['extreme_sales_outlier_share'], 2)}** ({q['extreme_sales_outlier_rule']})\n"
            f"- Hourly sales sum matching daily sale_amount: **{pct(q['hours_sale_matches_daily_sale_rate'])}**\n"
            f"- Invalid hourly arrays: sales {q['rows_invalid_hours_sale']}, stock status {q['rows_invalid_hours_stock_status']}"
        )
        st.caption(f"Source: {meta['data_source']}. Sample file: {meta['sample_file']}. Pipeline run (UTC): {meta['run_utc']}.")
        with st.expander("Raw quality report (JSON)"):
            st.json(q)

    with tab3:
        for line in eda.eda_findings(daily, art["hourly"]):
            st.markdown(f"- {line}")
        st.subheader("Daily trend")
        plot(eda.fig_daily_trend(daily), key="de_trend")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Weekday pattern")
            plot(eda.fig_dow(daily), key="de_dow")
        with c2:
            st.subheader("Out-of-stock hours per day")
            plot(eda.fig_stockout_hours(daily), key="de_hours")
        st.subheader("Hourly profile")
        plot(eda.fig_hourly(art["hourly"]), key="de_hourly")
        st.subheader("Promotions, holidays and stockouts")
        plot(eda.fig_promo(daily), key="de_promo")
        c3, c4 = st.columns(2)
        ps = eda.product_summary(daily)
        with c3:
            st.subheader("High-demand products")
            plot(eda.fig_top_bottom(ps, "product_id", 10, True, "Product"), key="de_top")
        with c4:
            st.subheader("Low-demand products")
            plot(eda.fig_top_bottom(ps, "product_id", 10, False, "Product"), key="de_bottom")
        st.subheader("Store-wise sales")
        ss = eda.store_summary(daily)
        plot(eda.fig_top_bottom(ss, "store_id", 15, True, "Store"), key="de_store")
