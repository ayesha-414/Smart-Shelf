import numpy as np
import pandas as pd
import pytest

from config.settings import PipelineConfig
from src.alerts.restock_priority import build_recommendations
from src.data.features import scoring_frame
from src.evaluation.evaluate import best_threshold, classification_metrics, forecast_metrics, multiclass_metrics
from src.forecasting.demand_model import forecast_all
from src.prediction.priority_tree import predict_priority, rule_priority, train_priority_tree
from src.prediction.stockout_model import (
    coefficient_table, explain_row, predict_stockout, risk_category, train_stockout_model,
)


# ------------------------------------------------------------ metrics
def test_forecast_metrics_known_values():
    m = forecast_metrics([10, 20], [12, 18])
    assert m["mae"] == 2 and m["rmse"] == 2 and abs(m["wmape"] - 4 / 30) < 1e-12 and m["bias"] == 0


def test_forecast_metrics_mask_and_nan():
    m = forecast_metrics([1, 2, np.nan, 4], [1, 4, 5, 4], mask=[True, True, True, False])
    assert m["n"] == 2 and m["mae"] == 1.0


def test_classification_metrics_confusion_matrix():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.8, 0.9])
    m = classification_metrics(y, p, 0.5)
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert abs(m["recall"] - 2 / 3) < 1e-9 and abs(m["precision"] - 2 / 3) < 1e-9


def test_single_class_gives_no_auc():
    assert classification_metrics(np.zeros(5), np.linspace(0, 1, 5))["roc_auc"] is None


def test_best_threshold_prefers_recall_with_beta():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    assert best_threshold(y, p, beta=2.0) <= best_threshold(y, p, beta=0.5)


def test_multiclass_metrics():
    m = multiclass_metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert m["accuracy"] == 0.75 and m["support"] == [1, 1, 2]


# ------------------------------------------------------------ logistic regression
@pytest.fixture(scope="module")
def so(splits):
    return train_stockout_model(splits, PipelineConfig())


def test_logreg_trains_and_beats_chance(so):
    bundle, test_pred = so
    t = bundle["metrics"]["test"]
    assert t["roc_auc"] is not None and t["roc_auc"] > 0.55
    assert 0 <= bundle["threshold"] <= 1
    assert set(test_pred["proba"].between(0, 1)) == {True}


def test_logreg_prediction_columns_and_categories(so, feats):
    bundle, _ = so
    s = scoring_frame(feats)
    out = predict_stockout(bundle, s)
    assert out["stockout_proba"].between(0, 1).all()
    assert set(out["risk_category"]) <= {"Low", "Medium", "High"}
    high = out["stockout_proba"] >= bundle["threshold"]
    assert (out.loc[high, "risk_category"] == "High").all()


def test_predict_requires_features(so, feats):
    with pytest.raises(ValueError):
        predict_stockout(so[0], feats.drop(columns=["sales_mean_7d"]))


def test_risk_category_cutoffs():
    assert risk_category(np.array([0.9, 0.3, 0.05]), 0.5, 0.5).tolist() == ["High", "Medium", "Low"]


def test_explanations_and_coefficients(so, feats):
    bundle, _ = so
    row = scoring_frame(feats).iloc[[0]]
    assert len(explain_row(bundle, row, top=5)) == 5
    assert len(coefficient_table(bundle)) == len(bundle["feature_columns"])


def test_preprocessing_fitted_on_train_only(splits):
    """The scaler inside the pipeline must reflect training data, not validation/test."""
    from src.data.features import FEATURE_COLUMNS
    from src.prediction.stockout_model import build_logreg

    tr = splits["train"]
    pipe = build_logreg().fit(tr[FEATURE_COLUMNS], tr["y_stockout"].astype(int))
    expected = tr["sales_mean_7d"].mean()
    idx = FEATURE_COLUMNS.index("sales_mean_7d")
    assert abs(pipe.named_steps["scale"].mean_[idx] - expected) < 1e-6


# ------------------------------------------------------------ decision tree + restocking
def test_rule_priority_matches_definition():
    assert rule_priority(np.array([0, 2, 9]), 5).tolist() == [0, 1, 2]


def test_tree_and_recommendations_end_to_end(prep, feats, splits, so):
    cfg = PipelineConfig()
    tree_bundle, _ = train_priority_tree(splits, cfg)
    assert tree_bundle["metrics"]["test"]["decision_tree"]["accuracy"] > 0
    s = scoring_frame(feats)
    s = pd.concat([s, predict_stockout(so[0], s), predict_priority(tree_bundle, s)], axis=1)
    fc = forecast_all(prep.daily, "moving_average", cfg, log=lambda *_: None)
    recs = build_recommendations(s, fc, cfg)
    assert len(recs) == len(s) and recs["rank"].tolist() == list(range(1, len(s) + 1))
    assert recs["final_priority"].isin(["Low", "Medium", "High"]).all()
    order = recs["final_priority"].map({"High": 2, "Medium": 1, "Low": 0})
    assert order.is_monotonic_decreasing
    assert (recs["assumed_lead_time_days"] == cfg.lead_time_days).all()
    assert recs["reason"].str.len().min() > 10


def test_recommendations_validate_inputs():
    with pytest.raises(ValueError):
        build_recommendations(pd.DataFrame({"store_id": [1]}), pd.DataFrame({"forecast": [1]}))
