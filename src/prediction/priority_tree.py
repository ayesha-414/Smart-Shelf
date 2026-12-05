"""Decision Tree restocking-priority classifier (CO5).

Target (a *derived* label built from the observed stockout hours of the next day)
    0 = Low    : no out-of-stock hour
    1 = Medium : 1 .. (severity_high_hours-1) out-of-stock hours
    2 = High   : >= severity_high_hours out-of-stock hours (06:00-22:00)

The dataset has no inventory or supplier fields, so this is the honest,
data-supported definition of "how urgent is restocking tomorrow".

Inputs are the same leakage-safe features as the logistic model (information up
to the end of today). The tree is compared with a transparent rule-based
baseline that simply maps *today's* stockout hours to a class (persistence).
Tree depth is tuned on the validation split by macro-F1; the test split is only
used for the final report.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from config.settings import PRIORITY_LEVELS, PipelineConfig
from src.data.features import FEATURE_COLUMNS, priority_from_hours
from src.evaluation.evaluate import multiclass_metrics

LABELS = [0, 1, 2]


def rule_priority(stockout_hours_today: np.ndarray, high_hours: int) -> np.ndarray:
    """Rule-based baseline: tomorrow's class = class implied by today's hours."""
    return priority_from_hours(stockout_hours_today, high_hours).astype(int)


def build_tree(max_depth: int, min_leaf: int, random_state: int = 42, class_weight="balanced") -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "tree",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_leaf,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_priority_tree(
    splits: Dict[str, pd.DataFrame],
    cfg: PipelineConfig = PipelineConfig(),
    feature_columns: List[str] = FEATURE_COLUMNS,
) -> Tuple[dict, pd.DataFrame]:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    ytr, yva, yte = (s["y_priority"].astype(int) for s in (tr, va, te))

    scores: Dict[str, float] = {}
    best_depth, best_f1 = cfg.tree_depth_grid[0], -1.0
    for d in cfg.tree_depth_grid:
        model = build_tree(d, cfg.tree_min_samples_leaf, cfg.random_state, cfg.tree_class_weight).fit(tr[feature_columns], ytr)
        f1 = multiclass_metrics(yva, model.predict(va[feature_columns]), LABELS)["macro_f1"]
        scores[str(d)] = f1
        if f1 > best_f1:
            best_f1, best_depth = f1, d

    model = build_tree(best_depth, cfg.tree_min_samples_leaf, cfg.random_state, cfg.tree_class_weight).fit(tr[feature_columns], ytr)
    tree = model.named_steps["tree"]
    pred_te = model.predict(te[feature_columns])
    rule_te = rule_priority(te["stockout_hours_today"].to_numpy(), cfg.severity_high_hours)
    majority = int(ytr.mode().iloc[0])

    metrics = {
        "target": (
            f"priority class from next-day out-of-stock hours: Low=0h, Medium=1..{cfg.severity_high_hours - 1}h, "
            f"High>={cfg.severity_high_hours}h (derived from observed stock_hour6_22_cnt)"
        ),
        "best_max_depth": int(best_depth),
        "validation_macro_f1_by_depth": scores,
        "class_balance": {
            "train": [int((ytr == l).sum()) for l in LABELS],
            "validation": [int((yva == l).sum()) for l in LABELS],
            "test": [int((yte == l).sum()) for l in LABELS],
            "labels": PRIORITY_LEVELS,
        },
        "test": {
            "decision_tree": multiclass_metrics(yte, pred_te, LABELS),
            "rule_baseline_today_hours": multiclass_metrics(yte, rule_te, LABELS),
            "majority_class": multiclass_metrics(yte, np.full(len(yte), majority), LABELS),
        },
        "rules_text": export_text(tree, feature_names=list(feature_columns), max_depth=4),
    }
    imp = pd.DataFrame({"feature": feature_columns, "importance": tree.feature_importances_})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    bundle = {
        "pipeline": model,
        "feature_columns": list(feature_columns),
        "classes": [int(c) for c in tree.classes_],
        "severity_high_hours": int(cfg.severity_high_hours),
        "metrics": metrics,
        "importances": imp,
    }
    test_pred = te[["store_id", "product_id", "dt"]].copy()
    test_pred["y_true"] = yte.to_numpy()
    test_pred["tree_pred"] = pred_te
    return bundle, test_pred


def predict_priority(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted priority class (0/1/2) and the model's probability of class High."""
    cols = bundle["feature_columns"]
    pipe = bundle["pipeline"]
    pred = pipe.predict(df[cols]).astype(int)
    proba = pipe.predict_proba(df[cols])
    classes = list(pipe.named_steps["tree"].classes_)
    p_high = proba[:, classes.index(2)] if 2 in classes else np.zeros(len(df))
    return pd.DataFrame({"tree_priority": pred, "tree_high_proba": p_high}, index=df.index)
