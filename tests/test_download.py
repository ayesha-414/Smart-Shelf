"""Download / verification / inspection tests using a LOCAL mock HTTP server (synthetic files)."""
import functools
import http.server
import threading

import pytest

from src.data.inspect_raw import inspect_files
from src.data.load_data import DatasetDownloadError, download_dataset, verify_parquet
from src.data.synthetic import make_synthetic_sample


@pytest.fixture()
def server(tmp_path):
    root = tmp_path / "site"
    (root / "data").mkdir(parents=True)
    df = make_synthetic_sample(n_stores=2, n_products=3, n_days=97, seed=1).drop(columns=["split_source"])
    cut = sorted(df["dt"].unique())[-7]
    df[df["dt"] < cut].to_parquet(root / "data" / "train.parquet", index=False)
    df[df["dt"] >= cut].to_parquet(root / "data" / "eval.parquet", index=False)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    handler = functools.partial(Quiet, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/{{path}}", root
    httpd.shutdown()


def test_download_verify_and_reuse(server, tmp_path):
    url, _ = server
    logs = []
    files = download_dataset(tmp_path / "raw", repo_id="x", url_template=url, log=logs.append)
    assert files["train"].name == "train.parquet" and files["eval"].parent == tmp_path / "raw"
    assert verify_parquet(files["train"])["rows"] > verify_parquet(files["eval"])["rows"]
    logs.clear()
    download_dataset(tmp_path / "raw", repo_id="x", url_template=url, log=logs.append)
    assert any("skipping download" in l for l in logs)


def test_unreadable_existing_file_is_never_silently_replaced(server, tmp_path):
    url, _ = server
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "train.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(DatasetDownloadError) as e:
        download_dataset(raw, repo_id="x", url_template=url, log=lambda *_: None)
    assert "NOT replaced" in str(e.value)
    assert (raw / "train.parquet").read_bytes() == b"not a parquet file"
    # an explicit --force replaces it (after the new file has been verified)
    files = download_dataset(raw, repo_id="x", url_template=url, log=lambda *_: None, force=True)
    assert verify_parquet(files["train"])["rows"] > 0


def test_bad_download_never_destroys_existing_good_file(server, tmp_path):
    url, root = server
    raw = tmp_path / "raw"
    download_dataset(raw, repo_id="x", url_template=url, log=lambda *_: None)
    good = (raw / "train.parquet").read_bytes()
    (root / "data" / "train.parquet").write_bytes(b"garbage from server")
    with pytest.raises(DatasetDownloadError):
        download_dataset(raw, repo_id="x", url_template=url, log=lambda *_: None, force=True)
    assert (raw / "train.parquet").read_bytes() == good
    assert not list(raw.glob("*.part"))


def test_partial_download_is_completed(server, tmp_path):
    url, root = server
    raw = tmp_path / "raw"
    raw.mkdir()
    full = (root / "data" / "train.parquet").read_bytes()
    (raw / "train.parquet.part").write_bytes(full[: len(full) // 2])
    files = download_dataset(raw, repo_id="x", url_template=url, log=lambda *_: None)
    assert files["train"].read_bytes() == full


def test_missing_remote_file_raises_clear_error(server, tmp_path):
    url, root = server
    (root / "data" / "eval.parquet").unlink()
    with pytest.raises(DatasetDownloadError):
        download_dataset(tmp_path / "raw", repo_id="x", url_template=url, log=lambda *_: None)


def test_inspection_report_contents(server, tmp_path):
    url, _ = server
    files = download_dataset(tmp_path / "raw", repo_id="x", url_template=url, log=lambda *_: None)
    rep = inspect_files(files, log=lambda *_: None)
    assert not rep["files"]["train"]["missing_expected_columns"]
    assert rep["hourly_arrays"]["stockout_encoding_check"]["verified"]
    cov = rep["coverage"]
    assert cov["eval_series_also_in_train_share"] == 1.0 and not cov["eval_dates_overlap_train_dates"]
    assert cov["days_per_series_min_median_max"] == [97, 97, 97]


def test_fetch_and_inspect_script_is_read_only_and_never_downloads(tmp_path, server):
    """Existing files in data/raw are inspected without being modified or re-downloaded."""
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path

    url, root = server
    home = tmp_path / "home"
    raw = home / "data" / "raw"
    raw.mkdir(parents=True)
    for n in ("train", "eval"):
        (raw / f"{n}.parquet").write_bytes((root / "data" / f"{n}.parquet").read_bytes())
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.glob("*.parquet")}
    script = Path(__file__).resolve().parent.parent / "scripts" / "fetch_and_inspect.py"
    env = {**os.environ, "SMARTSHELF_HOME": str(home), "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (raw / "inspection_report.json").exists()
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.glob("*.parquet")}
    assert before == after
    assert not list(raw.glob("*.part"))
    rep = __import__("json").loads((raw / "inspection_report.json").read_text())
    assert rep["files"]["train"]["rows"] > 0 and rep["coverage"]["n_series_total"] == 6


def test_fetch_and_inspect_reports_missing_files_without_downloading(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "fetch_and_inspect.py"
    env = {**os.environ, "SMARTSHELF_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 1 and "missing train.parquet, eval.parquet" in r.stderr
