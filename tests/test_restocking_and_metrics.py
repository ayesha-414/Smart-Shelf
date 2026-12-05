import numpy as np
import pandas as pd
import pytest

from config.settings import PipelineConfig
from src.alerts.restock_priority import build_recommendations
from src.evaluation.evaluate import calibration_table, classification_metrics


def _scoring(**over):
    base = {
        "store_id": [1, 1, 2], "product_id": [10, 11, 10], "series_id": ["a", "b", "c"], "dt": pd.Timestamp("2024-07-02"),
        "stockout_proba": [0.9, 0.5, 0.05], "risk_category": ["High", "Medium", "Low"],
        "stockout_rate_7d": [1.0, 0.5, 0.0], "sales_mean_7d": [5.0, 3.0, 1.0], "stockout_hours_today": [10, 3, 0],
        "tree_priority": [0, 0, 0],
    }
    base.update(over)
    return pd.DataFrame(base)


def _fc():
    rows = []
    for (s, p), v in {(1, 10): 7.0, (1, 11): 3.5, (2, 10): 1.4}.items():
        rows += [{"store_id": s, "product_id": p, "forecast": v / 7 * 7 / 7 * 1.0} for _ in range(7)]
    return pd.DataFrame(rows)


def test_priority_score_matches_formula_and_ranking():
    cfg = PipelineConfig()
    fc = _fc()
    recs = build_recommendations(_scoring(), fc, cfg)
    w = np.array([cfg.weight_probability, cfg.weight_demand, cfg.weight_recent_stockouts])
    w = w / w.sum()
    r = recs.set_index("series_id")
    # demand percentile of forecast_demand among 3 series: ranks 3,2,1 -> 1.0, 0.667, 0.333
    exp_a = w[0] * 0.9 + w[1] * 1.0 + w[2] * 1.0
    exp_c = w[0] * 0.05 + w[1] * (1 / 3) + w[2] * 0.0
    assert r.loc["a", "priority_score"] == pytest.approx(exp_a)
    assert r.loc["c", "priority_score"] == pytest.approx(exp_c)
    assert recs["series_id"].tolist() == ["a", "b", "c"]
    assert r.loc["a", "final_priority"] == "High" and r.loc["c", "final_priority"] == "Low"


def test_tree_can_raise_but_never_lower_priority():
    recs = build_recommendations(_scoring(tree_priority=[0, 0, 2]), _fc(), PipelineConfig()).set_index("series_id")
    assert recs.loc["c", "final_priority"] == "High"      # raised by the tree
    assert recs.loc["a", "final_priority"] == "High"      # not lowered by tree=0


def test_assumptions_are_exposed_and_never_called_inventory():
    cfg = PipelineConfig(lead_time_days=3.0, safety_factor=0.5)
    recs = build_recommendations(_scoring(), _fc(), cfg)
    assert (recs["assumed_lead_time_days"] == 3.0).all() and (recs["assumed_safety_factor"] == 0.5).all()
    daily = recs["forecast_demand"] / recs["forecast_days"]
    assert np.allclose(recs["assumed_lead_time_need_units"], daily * 3.0 * 1.5)
    assert not any("inventory" in c.lower() or "on_hand" in c.lower() or "stock_on" in c.lower() for c in recs.columns)


def test_series_without_forecast_falls_back_and_is_flagged():
    fc = _fc().iloc[:14]  # only the first two series have forecasts
    recs = build_recommendations(_scoring(), fc, PipelineConfig()).set_index("series_id")
    assert recs.loc["c", "forecast_source"] == "velocity_fallback" and recs.loc["a", "forecast_source"] == "model"


def test_classification_metrics_extra_fields():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.6, 0.4, 0.8, 0.9, 0.2, 0.7, 0.3])
    m = classification_metrics(y, p, 0.5)
    assert m["alert_rate"] == pytest.approx(0.5)             # 4 of 8 flagged
    assert m["lift"] == pytest.approx(m["precision"] / 0.5)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    always = classification_metrics(y, np.ones(8), 0.5)
    assert always["recall"] == 1.0 and always["precision"] == pytest.approx(0.5) and always["lift"] == pytest.approx(1.0)


def test_calibration_table_bins():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    cal = calibration_table(y, p, bins=10)
    assert len(cal) == 10 and sum(c["n"] for c in cal) == 1000
    assert all(abs(c["mean_predicted"] - c["observed_rate"]) < 0.15 for c in cal)
    assert calibration_table(y[:10], p[:10]) == []
