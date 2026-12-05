"""Shared dashboard helpers: theme, artefact loading, KPI cards, series picker."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import streamlit as st

from config.settings import Paths, get_paths
from src.analysis.eda import BLUE, ORANGE, RISK_COLORS  # noqa: F401  (re-exported for pages)

PRIORITY_COLORS = RISK_COLORS

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.ss-kpi {border: 1px solid rgba(128,128,128,0.25); border-radius: 10px; padding: 14px 16px; height: 100%;}
.ss-kpi .lbl {font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.7;}
.ss-kpi .val {font-size: 1.85rem; font-weight: 650; line-height: 1.15; margin-top: 2px;}
.ss-kpi .sub {font-size: 0.8rem; opacity: 0.65; margin-top: 2px;}
.ss-kpi.bad {border-left: 5px solid #e34948;}
.ss-kpi.warn {border-left: 5px solid #eda100;}
.ss-kpi.good {border-left: 5px solid #1baf7a;}
.ss-kpi.info {border-left: 5px solid #2a78d6;}
.ss-note {border-left: 4px solid #2a78d6; padding: 8px 12px; margin: 6px 0 12px 0; font-size: 0.9rem;
          background: rgba(42,120,214,0.08); border-radius: 4px;}
.ss-warn {border-left: 4px solid #e34948; padding: 8px 12px; margin: 6px 0 12px 0; font-size: 0.9rem;
          background: rgba(227,73,72,0.10); border-radius: 4px;}
</style>
"""


def setup_page() -> None:
    st.set_page_config(page_title="SmartShelf", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- rendering helpers
def plot(fig, key: Optional[str] = None) -> None:
    """Render a Plotly figure across Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    kwargs.setdefault("hide_index", True)
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def kpi(label: str, value: str, sub: str = "", tone: str = "info") -> str:
    return (
        f'<div class="ss-kpi {tone}"><div class="lbl">{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>'
    )


def kpi_row(items: list) -> None:
    cols = st.columns(len(items))
    for col, (label, value, sub, tone) in zip(cols, items):
        col.markdown(kpi(label, value, sub, tone), unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="{"ss-warn" if warn else "ss-note"}">{text}</div>', unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def pct(x: Optional[float], digits: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.{digits}f}%"


def num(x: Optional[float], digits: int = 3) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}f}"


# ---------------------------------------------------------------- artefacts
REQUIRED_OUTPUTS = [
    "metrics.json",
    "run_metadata.json",
    "recommendations.parquet",
    "forecasts.parquet",
    "scoring_features.parquet",
    "test_predictions.parquet",
    "coefficients.parquet",
    "tree_importances.parquet",
    "tree_rules.txt",
]


def _missing(paths: Paths) -> list:
    miss = [f"outputs/{n}" for n in REQUIRED_OUTPUTS if not (paths.outputs / n).exists()]
    miss += [f"data/processed/{n}" for n in ("daily.parquet", "hourly_profile.parquet", "quality_report.json")
             if not (paths.data_processed / n).exists()]
    miss += [f"models/{n}" for n in ("stockout_logreg.joblib", "priority_tree.joblib") if not (paths.models / n).exists()]
    return miss


@st.cache_data(show_spinner="Loading analysis results ...")
def _load(base: str, signature: tuple) -> dict:
    p = Paths(Path(base))
    out = {
        "daily": pd.read_parquet(p.data_processed / "daily.parquet"),
        "hourly": pd.read_parquet(p.data_processed / "hourly_profile.parquet"),
        "quality": json.loads((p.data_processed / "quality_report.json").read_text()),
        "metrics": json.loads((p.outputs / "metrics.json").read_text()),
        "meta": json.loads((p.outputs / "run_metadata.json").read_text()),
        "recs": pd.read_parquet(p.outputs / "recommendations.parquet"),
        "forecasts": pd.read_parquet(p.outputs / "forecasts.parquet"),
        "scoring": pd.read_parquet(p.outputs / "scoring_features.parquet"),
        "test_pred": pd.read_parquet(p.outputs / "test_predictions.parquet"),
        "coefs": pd.read_parquet(p.outputs / "coefficients.parquet"),
        "tree_imp": pd.read_parquet(p.outputs / "tree_importances.parquet"),
        "tree_rules": (p.outputs / "tree_rules.txt").read_text(),
    }
    return out


@st.cache_resource(show_spinner=False)
def _models(base: str, signature: tuple) -> dict:
    p = Paths(Path(base))
    return {
        "stockout": joblib.load(p.models / "stockout_logreg.joblib"),
        "tree": joblib.load(p.models / "priority_tree.joblib"),
    }


def load_artifacts() -> Optional[dict]:
    """Return all artefacts, or None (after showing guidance) if the pipeline has not been run."""
    paths = get_paths()
    miss = _missing(paths)
    if miss:
        st.title("SmartShelf")
        note("No trained results found yet. Run the pipeline first (see README):", warn=True)
        st.code("python scripts/download_data.py --n-series 500\npython scripts/run_pipeline.py", language="powershell")
        st.caption("Missing: " + ", ".join(miss))
        return None
    files = [paths.outputs / n for n in REQUIRED_OUTPUTS] + [paths.models / "stockout_logreg.joblib"]
    sig = tuple(f.stat().st_mtime_ns for f in files)
    art = dict(_load(str(paths.base), sig))
    art.update(_models(str(paths.base), sig))
    return art


def synthetic_banner(art: dict) -> None:
    if art["meta"].get("synthetic"):
        note(
            "SYNTHETIC DEVELOPMENT DATA - every number in this dashboard comes from generated data and "
            "says nothing about real-world performance. Run the pipeline on the real dataset to replace it.",
            warn=True,
        )


# ---------------------------------------------------------------- series picker
def series_label(store_id: int, product_id: int) -> str:
    return f"Store {store_id} - Product {product_id}"


def series_selector(art: dict, key: str, default_high_risk: bool = True):
    """Selectbox over series (largest first). Returns (store_id, product_id, history_df)."""
    daily = art["daily"]
    totals = daily.groupby(["store_id", "product_id"])["sale_amount"].sum().sort_values(ascending=False)
    options = [(int(s), int(p)) for s, p in totals.index[:5000]]
    index = 0
    if default_high_risk and len(art["recs"]):
        top = art["recs"].iloc[0]
        cand = (int(top["store_id"]), int(top["product_id"]))
        if cand in options:
            index = options.index(cand)
    sel = st.selectbox(
        "Store - product series",
        options,
        index=index,
        format_func=lambda k: series_label(*k),
        key=f"series_{key}",
        help="Series are listed from highest to lowest total sales. The default is the top restocking priority.",
    )
    hist = daily[(daily["store_id"] == sel[0]) & (daily["product_id"] == sel[1])].sort_values("dt")
    return sel[0], sel[1], hist
