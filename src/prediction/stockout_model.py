"""Logistic Regression stockout classifier (CO3).

Task: predict ``y_stockout`` - will a store-product series have at least one
out-of-stock hour (06:00-22:00) in the next ``horizon_days`` day(s)? The model
returns a calibrated-by-construction *probability*; a decision threshold,
chosen on the validation set to maximise F-beta (beta=2, recall-weighted),
turns it into a predicted status and risk category.

Why Logistic Regression: it is the syllabus model for binary outcomes, gives
probabilities, is fast on millions of rows, and its coefficients are directly
interpretable (odds ratios) which matters for retail managers.

All preprocessing (median imputation, standardisation) lives *inside* the
sklearn Pipeline, so it is fitted on the training split only.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import PipelineConfig
from src.data.features import FEATURE_COLUMNS
from src.evaluation.evaluate import (
    best_threshold, calibration_table, classification_metrics, cluster_bootstrap_ci, roc_points,
)


def build_logreg(C: float = 1.0, random_state: int = 42, class_weight=None) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=random_state),
            ),
        ]
    )


def train_stockout_model(
    splits: Dict[str, pd.DataFrame],
    cfg: PipelineConfig = PipelineConfig(),
    feature_columns: List[str] = FEATURE_COLUMNS,
) -> Tuple[dict, pd.DataFrame]:
    """Train, tune on validation, evaluate on test. Returns ``(bundle, test_predictions)``."""
    tr, va, te = splits["train"], splits["val"], splits["test"]
    ytr, yva, yte = (s["y_stockout"].astype(int) for s in (tr, va, te))
    if ytr.nunique() < 2:
        raise ValueError("The training split contains only one class; cannot train a classifier.")

    notes: List[str] = []
    auc_by_c: Dict[str, float] = {}
    best_c, best_auc = 1.0, -1.0
    for c in cfg.logreg_c_grid:
        pipe = build_logreg(c, cfg.random_state, cfg.logreg_class_weight).fit(tr[feature_columns], ytr)
        if yva.nunique() == 2:
            auc = float(roc_auc_score(yva, pipe.predict_proba(va[feature_columns])[:, 1]))
            auc_by_c[str(c)] = auc
            if auc > best_auc:
                best_auc, best_c = auc, c
    if best_auc < 0:
        notes.append("Validation split had a single class: default C=1.0 and threshold 0.5 were used.")

    model = build_logreg(best_c, cfg.random_state, cfg.logreg_class_weight).fit(tr[feature_columns], ytr)
    p_va = model.predict_proba(va[feature_columns])[:, 1]
    p_te = model.predict_proba(te[feature_columns])[:, 1]
    thr = best_threshold(yva, p_va, cfg.f_beta) if yva.nunique() == 2 else 0.5

    # Baselines use only information available at prediction time (no tuning on test data).
    base_always_no = classification_metrics(yte, np.zeros(len(yte)), 0.5, cfg.f_beta)
    base_always_yes = classification_metrics(yte, np.ones(len(yte)), 0.5, cfg.f_beta)
    base_persist = classification_metrics(yte, te["stockout_today"].to_numpy(), 0.5, cfg.f_beta)
    base_rate7 = classification_metrics(yte, te["stockout_rate_7d"].fillna(0.0).to_numpy(), 0.5, cfg.f_beta)

    test_m = classification_metrics(yte, p_te, thr, cfg.f_beta)
    if test_m["alert_rate"] > 0.85:
        notes.append(
            f"The tuned threshold ({thr:.2f}) flags {test_m['alert_rate']:.0%} of test rows as stockouts, so a high "
            "recall is largely produced by flagging almost everything. Judge the model by lift, precision and ROC-AUC, "
            "not recall alone."
        )
    if test_m["f_beta"] <= base_always_yes["f_beta"] + 1e-9:
        notes.append(
            f"On the test set F{cfg.f_beta:g} ({test_m['f_beta']:.3f}) does not exceed the trivial 'always predict stockout' "
            f"baseline ({base_always_yes['f_beta']:.3f})."
        )
    if (test_m["roc_auc"] is not None and base_persist["roc_auc"] is not None
            and test_m["roc_auc"] <= base_persist["roc_auc"]):
        notes.append("Test ROC-AUC is not better than the simple 'stockout today' persistence rule.")
    groups = (te["store_id"].astype(str) + "_" + te["product_id"].astype(str)).to_numpy()
    ci = cluster_bootstrap_ci(yte, p_te, groups, thr, seed=cfg.random_state)

    metrics = {
        "target": f"any out-of-stock hour (06-22) in the next {cfg.horizon_days} day(s)",
        "best_C": float(best_c),
        "validation_roc_auc_by_C": auc_by_c,
        "threshold": float(thr),
        "threshold_rule": f"maximises F{cfg.f_beta:g} on the validation split",
        "risk_medium_factor": float(cfg.risk_medium_factor),
        "class_balance": {
            "train": float(ytr.mean()),
            "validation": float(yva.mean()),
            "test": float(yte.mean()),
            "handling": f"class_weight={cfg.logreg_class_weight!r} in LogisticRegression + recall-weighted threshold",
        },
        "validation": classification_metrics(yva, p_va, thr, cfg.f_beta),
        "test": test_m,
        "test_confidence_intervals": ci,
        "test_at_threshold_0.5": classification_metrics(yte, p_te, 0.5, cfg.f_beta),
        "baselines_test": {
            "always_predict_no_stockout": base_always_no,
            "always_predict_stockout": base_always_yes,
            "persistence_stockout_today": base_persist,
            "recent_7d_stockout_rate_ge_0.5": base_rate7,
        },
        "calibration_test": calibration_table(yte, p_te),
        "roc_test": roc_points(yte, p_te),
        "notes": notes,
    }
    bundle = {
        "pipeline": model,
        "feature_columns": list(feature_columns),
        "threshold": float(thr),
        "risk_medium_factor": float(cfg.risk_medium_factor),
        "metrics": metrics,
    }
    test_pred = te[["store_id", "product_id", "dt"]].copy()
    test_pred["y_true"] = yte.to_numpy()
    test_pred["proba"] = p_te
    return bundle, test_pred


def risk_category(proba: np.ndarray, threshold: float, medium_factor: float = 0.5) -> np.ndarray:
    """High if p >= threshold, Medium if p >= factor*threshold, else Low."""
    p = np.asarray(proba, dtype=float)
    return np.where(p >= threshold, "High", np.where(p >= threshold * medium_factor, "Medium", "Low"))


def predict_stockout(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Probability, predicted status and risk category for the rows of ``df``."""
    cols = bundle["feature_columns"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot predict - missing feature columns: {missing}")
    p = bundle["pipeline"].predict_proba(df[cols])[:, 1]
    return pd.DataFrame(
        {
            "stockout_proba": p,
            "predicted_stockout": (p >= bundle["threshold"]).astype(int),
            "risk_category": risk_category(p, bundle["threshold"], bundle.get("risk_medium_factor", 0.5)),
        },
        index=df.index,
    )


def coefficient_table(bundle: dict) -> pd.DataFrame:
    """Standardised coefficients and odds ratios (per +1 standard deviation)."""
    coef = bundle["pipeline"].named_steps["clf"].coef_[0]
    out = pd.DataFrame({"feature": bundle["feature_columns"], "coefficient": coef})
    out["odds_ratio_per_sd"] = np.exp(out["coefficient"])
    out["abs_coefficient"] = out["coefficient"].abs()
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def explain_row(bundle: dict, row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Per-feature contribution (coefficient x standardised value) to the log-odds."""
    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    z = pipe[:-1].transform(row[cols])[0]
    coef = pipe.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"feature": cols, "value": row[cols].iloc[0].to_numpy(), "contribution": coef * z})
    out["abs"] = out["contribution"].abs()
    return out.sort_values("abs", ascending=False).head(top).drop(columns="abs").reset_index(drop=True)
