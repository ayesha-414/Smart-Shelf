"""End-to-end test on SYNTHETIC data inside a temporary SMARTSHELF_HOME."""
import json
import os

import pytest

from config.settings import get_paths
from src.data.load_data import build_sample, extract_sample, select_series
from src.data.synthetic import write_synthetic


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARTSHELF_HOME", str(tmp_path))
    return get_paths().ensure()


def test_full_pipeline_writes_all_artifacts(home):
    from src.pipeline import run_pipeline

    write_synthetic(home.sample_file, n_stores=4, n_products=5, seed=3)
    metrics = run_pipeline(home.sample_file, log=lambda *_: None, allow_synthetic=True)
    for name in ("metrics.json", "run_metadata.json", "recommendations.parquet", "forecasts.parquet",
                 "scoring_features.parquet", "test_predictions.parquet", "coefficients.parquet", "tree_rules.txt"):
        assert (home.outputs / name).exists(), name
    assert (home.models / "stockout_logreg.joblib").exists() and (home.models / "priority_tree.joblib").exists()
    meta = json.loads((home.outputs / "run_metadata.json").read_text())
    assert meta["synthetic"] is True
    assert set(metrics) == {"stockout", "priority_tree", "forecasting", "split_boundaries"}


def test_saved_model_reloads_and_predicts(home):
    import joblib

    from src.data.features import scoring_frame
    from src.data.preprocess import load_processed
    from src.data.features import build_features
    from src.pipeline import run_pipeline
    from src.prediction.stockout_model import predict_stockout

    write_synthetic(home.sample_file, n_stores=3, n_products=4, seed=5)
    run_pipeline(home.sample_file, log=lambda *_: None, allow_synthetic=True)
    bundle = joblib.load(home.models / "stockout_logreg.joblib")
    prep = load_processed(home)
    out = predict_stockout(bundle, scoring_frame(build_features(prep.daily)))
    assert out["stockout_proba"].between(0, 1).all()


def test_missing_sample_gives_helpful_error(home):
    from src.pipeline import run_pipeline

    with pytest.raises(FileNotFoundError) as e:
        run_pipeline(home.data_samples / "nope.parquet", log=lambda *_: None)
    assert "download_data.py" in str(e.value)


def test_sampling_selects_complete_series_and_is_reproducible(home, raw):
    p = home.data_raw / "train.parquet"
    raw.drop(columns=["split_source"]).to_parquet(p, index=False)
    k1 = select_series([p], n_series=5, seed=1)
    k2 = select_series([p], n_series=5, seed=1)
    assert k1.equals(k2) and len(k1) == 5
    df = extract_sample({"train": p}, k1, log=lambda *_: None)
    assert df.groupby(["store_id", "product_id"]).size().eq(97).all()


def test_build_sample_writes_manifest(home, raw):
    p = home.data_raw / "train.parquet"
    raw.drop(columns=["split_source"]).to_parquet(p, index=False)
    out = build_sample({"train": p}, home.sample_file, n_series=4, log=lambda *_: None)
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    assert man["synthetic"] is False and man["n_series"] == 4


def test_schema_error_on_wrong_file(home):
    import pandas as pd

    from src.data.load_data import SchemaError

    p = home.data_raw / "wrong.parquet"
    pd.DataFrame({"a": [1], "store_id": [1], "product_id": [1], "dt": ["2024-01-01"]}).to_parquet(p)
    with pytest.raises(SchemaError):
        select_series([p], n_series=1)


def test_dashboard_pages_render_without_exceptions(home, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from src.pipeline import run_pipeline

    write_synthetic(home.sample_file, n_stores=4, n_products=5, seed=9)
    run_pipeline(home.sample_file, log=lambda *_: None, allow_synthetic=True)
    app = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    at = AppTest.from_file(app, default_timeout=180).run()
    assert not at.exception
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
        assert not [e for e in at.error if "could not be rendered" in e.value], page


def test_dashboard_guides_user_when_no_results(home):
    from streamlit.testing.v1 import AppTest

    app = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception
    assert any("No trained results" in m.value for m in at.markdown)


def test_pipeline_refuses_synthetic_data_by_default(home):
    from src.pipeline import run_pipeline

    write_synthetic(home.sample_file, n_stores=3, n_products=3, seed=1)
    with pytest.raises(ValueError) as e:
        run_pipeline(home.sample_file, log=lambda *_: None)
    assert "SYNTHETIC" in str(e.value)
    assert not (home.outputs / "metrics.json").exists()


def test_synthetic_generator_never_touches_the_real_sample_path(home):
    import subprocess
    import sys
    from pathlib import Path

    real = home.sample_file
    real.write_bytes(b"REAL-SAMPLE-PLACEHOLDER")
    script = Path(__file__).resolve().parent.parent / "scripts" / "make_synthetic_data.py"
    env = {**os.environ, "SMARTSHELF_HOME": str(home.base)}
    r = subprocess.run([sys.executable, str(script), "--stores", "2", "--products", "2"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert real.read_bytes() == b"REAL-SAMPLE-PLACEHOLDER"
    assert home.synthetic_file.exists()


def test_manifest_records_provenance(home, raw):
    p = home.data_raw / "train.parquet"
    raw.drop(columns=["split_source"]).to_parquet(p, index=False)
    out = build_sample({"train": p}, home.sample_file, n_series=4, log=lambda *_: None)
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    assert man["raw_files"]["train"]["rows"] == len(raw) and man["raw_files"]["train"]["size_bytes"] > 0
    assert man["n_series_eligible_complete"] >= 4 and len(man["series_keys_sha256"]) == 64
    assert man["days_required_per_series"] == 97


def test_raw_files_are_not_modified_by_sampling_or_pipeline(home, raw):
    import hashlib

    p = home.data_raw / "train.parquet"
    raw.drop(columns=["split_source"]).to_parquet(p, index=False)
    h0 = hashlib.sha256(p.read_bytes()).hexdigest()
    build_sample({"train": p}, home.sample_file, n_series=4, log=lambda *_: None)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h0


def test_saved_scores_match_reloaded_model(home):
    import joblib
    import pandas as pd

    from src.pipeline import run_pipeline
    from src.prediction.stockout_model import predict_stockout

    write_synthetic(home.sample_file, n_stores=3, n_products=4, seed=5)
    run_pipeline(home.sample_file, log=lambda *_: None, allow_synthetic=True)
    bundle = joblib.load(home.models / "stockout_logreg.joblib")
    scoring = pd.read_parquet(home.outputs / "scoring_features.parquet")
    again = predict_stockout(bundle, scoring)
    assert (again["stockout_proba"] - scoring["stockout_proba"]).abs().max() < 1e-12
    recs = pd.read_parquet(home.outputs / "recommendations.parquet")
    merged = recs.merge(scoring[["store_id", "product_id", "stockout_proba"]], on=["store_id", "product_id"], suffixes=("", "_s"))
    assert (merged["stockout_proba"] - merged["stockout_proba_s"]).abs().max() < 1e-12


def test_dashboard_handles_missing_output_file_gracefully(home):
    from streamlit.testing.v1 import AppTest

    from src.pipeline import run_pipeline

    write_synthetic(home.sample_file, n_stores=3, n_products=3, seed=2)
    run_pipeline(home.sample_file, log=lambda *_: None, allow_synthetic=True)
    (home.outputs / "coefficients.parquet").unlink()
    app = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception
    assert any("No trained results" in m.value for m in at.markdown)
