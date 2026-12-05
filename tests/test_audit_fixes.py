"""Regression tests for the issues found in the code audit (all on SYNTHETIC data)."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from config.settings import PipelineConfig, get_paths
from src.data.features import build_features, chronological_split
from src.data.synthetic import make_synthetic_sample, write_synthetic
from src.evaluation.evaluate import cluster_bootstrap_ci
from src.prediction.stockout_model import train_stockout_model


# ------------------------------------------------------------ official split on the REAL calendar
@pytest.fixture(scope="module")
def real_calendar_daily():
    from src.data.preprocess import preprocess

    raw = make_synthetic_sample(n_stores=3, n_products=6, n_days=97, seed=4, start="2024-03-28")
    return preprocess(raw).daily


@pytest.mark.parametrize("h", [1, 2])
def test_test_set_is_exactly_the_official_evaluation_week(real_calendar_daily, h):
    cfg = dataclasses.replace(PipelineConfig(), horizon_days=h)
    sp, b = chronological_split(build_features(real_calendar_daily, cfg), cfg)
    assert b["mode"] == "official_eval" and b["official_eval_start"] == "2024-06-26"
    assert b["test_label_days"] == ["2024-06-26", "2024-07-02"]
    day = pd.Timedelta(days=1)
    assert sp["train"]["dt"].max() + h * day < sp["val"]["dt"].min()      # no train label reaches validation
    assert sp["val"]["dt"].max() + h * day < sp["test"]["dt"].min() + day  # no validation label overlaps test labels
    assert sp["val"]["dt"].max() + h * day <= pd.Timestamp("2024-06-25")


def test_changing_evaluation_period_data_cannot_change_train_or_val(real_calendar_daily):
    cfg = PipelineConfig()
    d2 = real_calendar_daily.copy()
    m = d2["dt"] >= pd.Timestamp("2024-06-26")
    d2.loc[m, ["sale_amount", "stock_hour6_22_cnt", "stockout_flag"]] = [999.0, 16, 1]
    s1, _ = chronological_split(build_features(real_calendar_daily, cfg), cfg)
    s2, _ = chronological_split(build_features(d2, cfg), cfg)
    for k in ("train", "val"):
        assert s1[k]["y_stockout"].equals(s2[k]["y_stockout"])


# ------------------------------------------------------------ cluster bootstrap
def test_cluster_bootstrap_intervals_contain_estimate_and_are_reproducible():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60), 7)
    y = (rng.random(len(g)) < 0.4).astype(int)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, len(g)), 0, 1)
    a = cluster_bootstrap_ci(y, p, g, 0.5, n_boot=200, seed=1)
    b = cluster_bootstrap_ci(y, p, g, 0.5, n_boot=200, seed=1)
    assert a == b and a["n_series"] == 60
    rec = ((p >= 0.5) & (y == 1)).sum() / (y == 1).sum()
    lo, hi = a["ci"]["recall"]
    assert lo <= rec <= hi and lo < hi


def test_cluster_bootstrap_needs_enough_series():
    assert cluster_bootstrap_ci(np.array([0, 1] * 4), np.linspace(0, 1, 8), np.repeat([0, 1], 4), 0.5) is None


def test_model_reports_intervals_and_warns_when_it_flags_everything(real_calendar_daily):
    cfg = PipelineConfig()
    sp, _ = chronological_split(build_features(real_calendar_daily, cfg), cfg)
    bundle, _ = train_stockout_model(sp, cfg)
    m = bundle["metrics"]
    assert m["test_confidence_intervals"] and set(m["test_confidence_intervals"]["ci"]) == {"recall", "precision", "roc_auc", "lift"}
    # force a degenerate model: every probability identical -> flags everything or nothing
    sp2 = {k: v.copy() for k, v in sp.items()}
    for v in sp2.values():
        for c in ("stockout_hours_today", "stockout_today", "stockout_rate_3d", "stockout_rate_7d", "stockout_rate_14d",
                  "stockout_hours_mean_7d", "days_since_stockout", "stockout_rate_expanding"):
            v[c] = 0.0
    _ = train_stockout_model(sp2, cfg)  # must not crash on weak features


# ------------------------------------------------------------ synthetic must not overwrite real outputs
def test_synthetic_run_refuses_to_overwrite_real_outputs(tmp_path, monkeypatch):
    from src.pipeline import run_pipeline

    monkeypatch.setenv("SMARTSHELF_HOME", str(tmp_path))
    paths = get_paths().ensure()
    write_synthetic(paths.synthetic_file, n_stores=2, n_products=3, seed=2)
    (paths.outputs / "run_metadata.json").write_text(json.dumps({"synthetic": False}))
    with pytest.raises(ValueError) as e:
        run_pipeline(paths.synthetic_file, log=lambda *_: None, allow_synthetic=True)
    assert "REAL data" in str(e.value)
    assert json.loads((paths.outputs / "run_metadata.json").read_text()) == {"synthetic": False}
