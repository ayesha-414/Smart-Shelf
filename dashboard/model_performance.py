"""Page 6 - Model performance."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import BLUE, ORANGE, header, kpi_row, note, num, pct, plot, show_df, synthetic_banner
from src.analysis import eda
from src.forecasting.demand_model import METHOD_LABELS


def _cm_fig(cm, labels, title):
    fig = go.Figure(go.Heatmap(z=cm, x=[f"Pred {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                               text=cm, texttemplate="%{text}", colorscale=[[0, "#f4f7fb"], [1, "#2a78d6"]], showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return eda.style(fig, 320, title)


def render(art: dict) -> None:
    header("Model performance", "All figures are computed on chronological hold-out data; nothing is hard-coded")
    synthetic_banner(art)
    m = art["metrics"]
    so, tr, fe = m["stockout"], m["priority_tree"], m["forecasting"]
    t = so["test"]

    tab1, tab2, tab3, tab4 = st.tabs(["Stockout classifier", "Priority decision tree", "Demand forecasting", "Limitations"])

    with tab1:
        sb = m["split_boundaries"]
        st.caption(
            f"Target: {so['target']}. Split mode: {sb.get('mode')}. Feature days - train {sb['train'][0]} to {sb['train'][1]} ({sb['train'][2]:,} rows), "
            f"validation {sb['val'][0]} to {sb['val'][1]} ({sb['val'][2]:,}), test {sb['test'][0]} to {sb['test'][1]} ({sb['test'][2]:,}). "
            f"Test labels (days being predicted): {sb['test_label_days'][0]} to {sb['test_label_days'][1]}"
            + (f"; official evaluation starts {sb['official_eval_start']}." if sb.get("official_eval_start") else ".")
        )
        kpi_row(
            [
                ("Recall", pct(t["recall"]), "stockouts caught", "good"),
                ("Precision", pct(t["precision"]), (f"lift {t['lift']:.2f}x vs base rate" if t.get("lift") else "alerts that were right"), "warn"),
                ("F1", num(t["f1"]), f"F{t['beta']:g} = {num(t['f_beta'])}", "info"),
                ("ROC-AUC", num(t["roc_auc"]), f"PR-AUC {num(t['pr_auc'])}", "info"),
                ("Accuracy", pct(t["accuracy"]), f"prevalence {pct(t['prevalence'])}", "info"),
            ]
        )
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            plot(_cm_fig(t["confusion_matrix"], ["No", "Yes"], f"Confusion matrix (threshold {so['threshold']:.2f})"), key="mp_cm")
        with c2:
            roc = so.get("roc_test")
            if roc:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], name="Logistic Regression", line=dict(color=BLUE, width=2.5)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(color="#8a8a85", dash="dash")))
                fig.update_xaxes(title_text="False positive rate")
                fig.update_yaxes(title_text="True positive rate")
                fig.update_layout(hovermode="closest")
                plot(eda.style(fig, 320, "ROC curve (test)"), key="mp_roc")
            else:
                st.info("ROC curve unavailable: the test split has a single class.")
        for n in so.get("notes", []):
            note(n, warn=True)
        ci = so.get("test_confidence_intervals")
        if ci:
            st.subheader("How certain are these test numbers?")
            rows = [{"Metric": k, "Estimate": t.get(k if k != "lift" else "lift"), "95% interval low": v[0], "95% interval high": v[1]}
                    for k, v in ci["ci"].items()]
            show_df(pd.DataFrame(rows).round(3))
            st.caption(f"{ci['method']} ({ci['n_boot']} resamples, {ci['n_series']} series). The test set covers only a few label days, "
                       "so intervals can be wide; do not over-interpret small differences between models.")
        st.subheader("Comparison with baselines (test split)")
        rows = []
        for name, d in [
            ("Logistic Regression (tuned threshold)", t),
            ("Logistic Regression (threshold 0.5)", so["test_at_threshold_0.5"]),
            ("Persistence: stockout today -> tomorrow", so["baselines_test"]["persistence_stockout_today"]),
            ("Recent rule: stockout on >= 50% of last 7 days", so["baselines_test"].get("recent_7d_stockout_rate_ge_0.5")),
            ("Always predict stockout", so["baselines_test"].get("always_predict_stockout")),
            ("Always predict no stockout", so["baselines_test"]["always_predict_no_stockout"]),
        ]:
            if d is None:
                continue
            rows.append({"Model": name, "Recall": d["recall"], "Precision": d["precision"], "F1": d["f1"], "Alert rate": d.get("alert_rate"),
                         "Lift": d.get("lift"), "Accuracy": d["accuracy"], "ROC-AUC": d["roc_auc"], "Brier": d.get("brier")})
        show_df(pd.DataFrame(rows).round(3))
        st.caption("Alert rate = share of series-days flagged. A model that flags almost everything has high recall but little value: compare "
                   "precision and lift with the 'always predict stockout' row. ROC-AUC/Brier of rule baselines use the raw 0/1 or rate as the score.")
        cal = so.get("calibration_test") or []
        if cal:
            cdf = pd.DataFrame(cal)
            figc = go.Figure()
            figc.add_trace(go.Scatter(x=cdf["mean_predicted"], y=cdf["observed_rate"], mode="lines+markers", name="Logistic Regression", line=dict(color=BLUE, width=2.5)))
            figc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect calibration", line=dict(color="#8a8a85", dash="dash")))
            figc.update_xaxes(title_text="Mean predicted probability", range=[0, 1])
            figc.update_yaxes(title_text="Observed stockout rate", range=[0, 1])
            figc.update_layout(hovermode="closest")
            plot(eda.style(figc, 320, "Calibration (test, equal-count bins)"), key="mp_cal")
        st.subheader("Class balance and tuning")
        cb = so["class_balance"]
        st.markdown(
            f"Stockout share - train **{pct(cb['train'])}**, validation **{pct(cb['validation'])}**, test **{pct(cb['test'])}**. "
            f"Handling: {cb['handling']}. Best C = {so['best_C']} (by validation ROC-AUC); threshold rule: {so['threshold_rule']}."
        )
        st.subheader("Standardised coefficients")
        co = art["coefs"].head(12).iloc[::-1]
        fig3 = go.Figure(go.Bar(y=co["feature"], x=co["coefficient"], orientation="h",
                                marker_color=[ORANGE if v > 0 else BLUE for v in co["coefficient"]]))
        fig3.update_layout(hovermode="closest")
        plot(eda.style(fig3, 400), key="mp_coef")

    with tab2:
        st.caption(f"Target: {tr['target']}")
        d, r, mj = tr["test"]["decision_tree"], tr["test"]["rule_baseline_today_hours"], tr["test"]["majority_class"]
        kpi_row(
            [
                ("Tree macro-F1", num(d["macro_f1"]), f"depth {tr['best_max_depth']} (tuned on validation)", "info"),
                ("Tree accuracy", pct(d["accuracy"]), "", "info"),
                ("Rule baseline macro-F1", num(r["macro_f1"]), "today's hours -> class", "warn"),
                ("Majority-class macro-F1", num(mj["macro_f1"]), "", "warn"),
            ]
        )
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            plot(_cm_fig(d["confusion_matrix"], ["Low", "Medium", "High"], "Decision tree confusion matrix (test)"), key="mp_tcm")
        with c2:
            imp = art["tree_imp"].head(10).iloc[::-1]
            fig = go.Figure(go.Bar(y=imp["feature"], x=imp["importance"], orientation="h", marker_color=BLUE))
            fig.update_layout(hovermode="closest")
            plot(eda.style(fig, 320, "Feature importance"), key="mp_timp")
        show_df(
            pd.DataFrame(
                [
                    {"Model": "Decision tree", "Accuracy": d["accuracy"], "Macro-F1": d["macro_f1"], "Recall High": d["per_class_recall"][2]},
                    {"Model": "Rule baseline", "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"], "Recall High": r["per_class_recall"][2]},
                    {"Model": "Majority class", "Accuracy": mj["accuracy"], "Macro-F1": mj["macro_f1"], "Recall High": mj["per_class_recall"][2]},
                ]
            ).round(3)
        )
        with st.expander("Decision logic (first levels of the tree)"):
            st.code(art["tree_rules"], language="text")

    with tab3:
        st.caption(
            f"{fe['n_series_evaluated']} series, {fe['horizon_days']}-day horizon. Selection: {fe['selection_rule']}. "
            f"Test window {fe['windows']['test'][0]} to {fe['windows']['test'][1]} equals the official evaluation period: {fe.get('test_window_is_official_eval')}. "
            f"Selected: {METHOD_LABELS.get(fe['best_method'], fe['best_method'])}."
        )
        rows = []
        for k in fe["methods"]:
            v, te = fe["metrics"]["validation"][k], fe["metrics"]["test"][k]
            rows.append({"Method": METHOD_LABELS.get(k, k), "Val MAE": v["mae"], "Test MAE": te["mae"], "Test RMSE": te["rmse"],
                         "Test wMAPE": te["wmape"], "Test bias": te["bias"], "Fallbacks": fe["fallback_counts"].get(k, 0)})
        df = pd.DataFrame(rows)
        show_df(df.round(4))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["Method"], y=df["Val MAE"], name="Validation MAE", marker_color=BLUE))
        fig.add_trace(go.Bar(x=df["Method"], y=df["Test MAE"], name="Test MAE", marker_color=ORANGE))
        fig.update_layout(barmode="group", hovermode="closest")
        plot(eda.style(fig, 340, "MAE by method"), key="mp_fc")
        st.caption("Bias is relative: negative = under-forecasting. Fallbacks = series where the model failed and a naive forecast was used.")

    with tab4:
        st.markdown(
            "- **Censored demand:** sales stop when stock runs out, so observed sales understate demand on stockout days.\n"
            "- **Short history:** about 90 days per series limits seasonality estimation to weekly patterns.\n"
            "- **No inventory data:** restocking quantities rely on labelled assumptions, not stock on hand.\n"
            "- **Sample, not full data:** results describe the sampled series, not the whole dataset.\n"
            "- **Stockout status values:** the meaning of hours_stock_status is verified against stock_hour6_22_cnt at preprocessing time "
            "(see Data explorer).\n"
            "- **Heuristic priority weights** are configuration, not learned parameters.\n"
            "- **Single time window:** one chronological test split; no rolling-origin repeats."
        )
        note("Metrics are only as good as the data they were computed on. Check the banner at the top of each page for synthetic data.")
