"""End-to-end training pipeline: sample -> clean -> features -> models -> outputs.

Run via ``python scripts/run_pipeline.py``. Every artefact the dashboard reads is
written here, so the dashboard never contains hard-coded predictions or metrics.
"""
from __future__ import annotations

import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import joblib
import pandas as pd

from config.settings import PipelineConfig, get_paths
from src.alerts.restock_priority import build_recommendations
from src.data.features import FEATURE_COLUMNS, build_features, chronological_split, scoring_frame
from src.data.load_data import load_sample, read_manifest
from src.data.preprocess import preprocess, save_processed
from src.forecasting.demand_model import evaluate_methods, forecast_all
from src.prediction.priority_tree import predict_priority, train_priority_tree
from src.prediction.stockout_model import coefficient_table, predict_stockout, train_stockout_model


def run_pipeline(
    sample_file: Optional[Path] = None,
    cfg: PipelineConfig = PipelineConfig(),
    log: Callable[[str], None] = print,
    allow_synthetic: bool = False,
) -> dict:
    """Run every stage and persist artefacts. Returns the metrics dictionary.

    Synthetic development samples are refused unless ``allow_synthetic=True`` so that
    generated data can never silently replace real-data results in ``outputs/``.
    """
    paths = get_paths().ensure()
    sample_file = Path(sample_file) if sample_file else paths.sample_file
    manifest = read_manifest(sample_file)
    if manifest.get("synthetic"):
        if not allow_synthetic:
            raise ValueError(
                f"{sample_file.name} is SYNTHETIC development data (see its .manifest.json). Refusing to train on it, "
                "because the results would overwrite outputs/. Use the real sample "
                "(python scripts/fetch_and_inspect.py --build-sample) or pass --allow-synthetic for software testing only."
            )
        prior = paths.outputs / "run_metadata.json"
        if prior.exists():
            try:
                prior_synthetic = bool(json.loads(prior.read_text()).get("synthetic", False))
            except (json.JSONDecodeError, OSError):
                prior_synthetic = False
            if not prior_synthetic:
                raise ValueError(
                    "outputs/ already holds results from REAL data; refusing to overwrite them with synthetic results. "
                    "For software testing, set a different SMARTSHELF_HOME first "
                    "(PowerShell: $env:SMARTSHELF_HOME = \"$PWD\\_scratch\")."
                )
        log("!! SYNTHETIC development data - results are NOT real-world performance !!")
    elif not manifest:
        log(f"WARNING: no manifest next to {sample_file.name}; the data provenance cannot be confirmed.")

    log("[1/7] Loading and cleaning data ...")
    raw = load_sample(sample_file)
    prep = preprocess(raw)
    save_processed(prep, paths)
    q = prep.quality
    log(f"      {q['rows_out']:,} rows | {q['n_series']:,} series | {q['date_min']} -> {q['date_max']}")
    if not q["stockout_encoding_check"].get("verified"):
        log("      WARNING: hours_stock_status encoding could not be verified against stock_hour6_22_cnt.")

    log("[2/7] Engineering features and chronological splits ...")
    feats = build_features(prep.daily, cfg)
    splits, bounds = chronological_split(feats, cfg)
    log(f"      split mode: {bounds['mode']}; feature days train {bounds['train'][:2]}, val {bounds['val'][:2]}, test {bounds['test'][:2]}")
    log(f"      test labels cover {bounds['test_label_days']} (official eval starts {bounds.get('official_eval_start', 'n/a')})")

    log("[3/7] Training Logistic Regression stockout model ...")
    so_bundle, so_test = train_stockout_model(splits, cfg)
    joblib.dump(so_bundle, paths.models / "stockout_logreg.joblib")
    so_test.to_parquet(paths.outputs / "test_predictions.parquet", index=False)
    coefficient_table(so_bundle).to_parquet(paths.outputs / "coefficients.parquet", index=False)
    tm = so_bundle["metrics"]["test"]
    log(f"      test recall={tm['recall']:.3f} precision={tm['precision']:.3f} roc_auc={tm['roc_auc']}")

    log("[4/7] Training Decision Tree priority model ...")
    tree_bundle, _ = train_priority_tree(splits, cfg)
    joblib.dump(tree_bundle, paths.models / "priority_tree.joblib")
    tree_bundle["importances"].to_parquet(paths.outputs / "tree_importances.parquet", index=False)
    (paths.outputs / "tree_rules.txt").write_text(tree_bundle["metrics"]["rules_text"])
    log(f"      tree macro-F1 (test)={tree_bundle['metrics']['test']['decision_tree']['macro_f1']:.3f}")

    log("[5/7] Evaluating demand forecasting methods ...")
    fc_eval = evaluate_methods(prep.daily, cfg, log=log)
    best = fc_eval["best_method"]
    log(f"      selected method (validation MAE): {best}")
    log("[6/7] Producing forecasts for every series ...")
    fc = forecast_all(prep.daily, best, cfg, log=log)
    fc.to_parquet(paths.outputs / "forecasts.parquet", index=False)
    joblib.dump(
        {"best_method": best, "horizon": cfg.forecast_horizon, "evaluation": fc_eval},
        paths.models / "forecast_selection.joblib",
    )

    log("[7/7] Scoring latest day and building restocking recommendations ...")
    score = scoring_frame(feats)
    score = pd.concat([score, predict_stockout(so_bundle, score), predict_priority(tree_bundle, score)], axis=1)
    score.to_parquet(paths.outputs / "scoring_features.parquet", index=False)
    recs = build_recommendations(score, fc, cfg)
    recs.to_parquet(paths.outputs / "recommendations.parquet", index=False)

    metrics = {
        "stockout": so_bundle["metrics"],
        "priority_tree": tree_bundle["metrics"],
        "forecasting": fc_eval,
        "split_boundaries": bounds,
    }
    (paths.outputs / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    meta = {
        "synthetic": bool(manifest.get("synthetic", False)),
        "data_source": manifest.get("source", "unknown"),
        "sample_file": str(sample_file.name),
        "n_series": q["n_series"],
        "date_min": q["date_min"],
        "date_max": q["date_max"],
        "as_of_date": str(score["dt"].max().date()),
        "feature_columns": FEATURE_COLUMNS,
        "config": asdict(cfg),
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }
    (paths.outputs / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    log("Done. Artefacts written to models/ and outputs/. Start the dashboard with: streamlit run app.py")
    return metrics
