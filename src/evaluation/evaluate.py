"""Metric helpers shared by training code, tests and the dashboard.

All functions return plain Python types (JSON-serialisable) so results can be
stored in ``outputs/metrics.json`` and re-read by the dashboard.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """MAE, RMSE, wMAPE and relative bias, optionally on a boolean mask of rows."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        y_true, y_pred = y_true[m], y_pred[m]
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    if y_true.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "wmape": float("nan"), "bias": float("nan"), "n": 0}
    err = y_pred - y_true
    total = float(np.abs(y_true).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "wmape": float(np.abs(err).sum() / total) if total > 0 else float("nan"),
        "bias": float(err.sum() / total) if total > 0 else float("nan"),
        "n": int(y_true.size),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> float:
    """Probability threshold that maximises F-beta (beta>1 favours recall)."""
    y_true = np.asarray(y_true).astype(int)
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    b2 = beta**2
    denom = b2 * prec + rec
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(denom > 0, (1 + b2) * prec * rec / denom, 0.0)
    if f.size == 0:
        return 0.5
    return float(thr[int(np.argmax(f))])


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5, beta: float = 2.0) -> dict:
    """Binary metrics at ``threshold`` plus threshold-free ROC-AUC / PR-AUC."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    both = len(np.unique(y_true)) == 2
    prevalence = float(y_true.mean()) if len(y_true) else float("nan")
    prec = float(precision_score(y_true, pred, zero_division=0))
    return {
        "n": int(len(y_true)),
        "prevalence": prevalence,
        "threshold": float(threshold),
        "alert_rate": float(pred.mean()) if len(pred) else float("nan"),  # share of rows flagged as stockout
        "lift": float(prec / prevalence) if prevalence and prevalence > 0 and pred.sum() > 0 else None,
        "brier": float(brier_score_loss(y_true, np.clip(proba, 0.0, 1.0))),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": prec,
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f_beta": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        "beta": float(beta),
        "roc_auc": float(roc_auc_score(y_true, proba)) if both else None,
        "pr_auc": float(average_precision_score(y_true, proba)) if both else None,
        "confusion_matrix": cm.astype(int).tolist(),  # [[TN, FP], [FN, TP]]
    }


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    n_boot: int = 300,
    seed: int = 42,
    level: float = 0.95,
) -> Optional[dict]:
    """Percentile confidence intervals that resample whole SERIES (clusters), not rows.

    Rows of one store-product are correlated, so a plain row bootstrap would give intervals
    that are too narrow. Returns ``None`` when there are fewer than 5 series.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    codes, uniq = pd.factorize(pd.Series(np.asarray(groups)))
    k = len(uniq)
    if k < 5 or len(y) == 0:
        return None
    members = [np.flatnonzero(codes == i) for i in range(k)]
    rng = np.random.default_rng(seed)
    out = {"recall": [], "precision": [], "roc_auc": [], "lift": []}
    for _ in range(int(n_boot)):
        idx = np.concatenate([members[i] for i in rng.integers(0, k, size=k)])
        yb, pb = y[idx], p[idx]
        pred = pb >= threshold
        tp = int((pred & (yb == 1)).sum())
        out["recall"].append(tp / max(int((yb == 1).sum()), 1))
        prec = tp / max(int(pred.sum()), 1)
        out["precision"].append(prec)
        prev = yb.mean()
        out["lift"].append(prec / prev if prev > 0 and pred.sum() > 0 else np.nan)
        out["roc_auc"].append(float(roc_auc_score(yb, pb)) if len(np.unique(yb)) == 2 else np.nan)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {
        "method": "percentile bootstrap resampling whole series",
        "level": level,
        "n_boot": int(n_boot),
        "n_series": int(k),
        "ci": {m: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for m, v in out.items()},
    }


def calibration_table(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> list:
    """Predicted vs observed stockout rate in equal-count probability bins."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if len(y) < bins * 5 or len(np.unique(p)) < 3:
        return []
    cat = pd.qcut(pd.Series(p), q=bins, duplicates="drop")
    df = pd.DataFrame({"p": p, "y": y, "bin": cat.cat.codes})
    g = df.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    return g.to_dict("records")


def roc_points(y_true: np.ndarray, proba: np.ndarray, max_points: int = 200) -> Optional[dict]:
    """ROC curve points (down-sampled) or None when only one class is present."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, proba)
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}


def multiclass_metrics(y_true: Sequence, y_pred: Sequence, labels: Sequence[int] = (0, 1, 2)) -> dict:
    """Accuracy, macro-F1 and per-class precision/recall for the priority classes."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_precision": [
            float(x) for x in precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        ],
        "per_class_recall": [
            float(x) for x in recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        ],
        "support": [int((y_true == l).sum()) for l in labels],
        "confusion_matrix": cm.astype(int).tolist(),
        "labels": labels,
    }
