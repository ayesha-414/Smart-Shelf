"""Dataset access: download, sample extraction and loading.

The full FreshRetailNet-50K train file holds 4.5M rows and each row carries two
24-value hourly arrays, so reading everything into memory is wasteful. The
sampling code therefore works in two memory-light passes over the parquet files:

1. read only ``store_id, product_id, dt`` and choose which store-product series
   to keep (complete series only, random with a fixed seed);
2. stream the files in batches and keep only the rows of the chosen series.

The same code path works for any number of series, so the pipeline can later be
run on the complete dataset (``n_series=0``) given enough RAM.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import pandas as pd

from config.settings import HF_FILES, HF_REPO_ID, REQUIRED_COLUMNS, SERIES_KEYS, manifest_path_for

Log = Callable[[str], None]


class DatasetDownloadError(RuntimeError):
    """Raised when the dataset files cannot be downloaded."""


class SchemaError(ValueError):
    """Raised when a file does not have the expected FreshRetailNet-50K columns."""


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
HF_BASE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def verify_parquet(path: Path) -> dict:
    """Open a parquet file with PyArrow and return basic facts (raises on corruption)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    return {"rows": int(pf.metadata.num_rows), "columns": list(pf.schema_arrow.names), "row_groups": int(pf.num_row_groups)}


def _remote_size(url: str, timeout: int = 60) -> Optional[int]:
    import requests

    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        n = r.headers.get("Content-Length")
        return int(n) if n else None
    except Exception:
        return None


def _download_file(url: str, target: Path, log: Log, retries: int = 5, chunk: int = 1 << 20, verify=None) -> Path:
    """HTTP download with resume (Range requests), size check and retries.

    The data is written to ``<target>.part`` and only moved over ``target`` after the size
    check and the optional ``verify(part_path)`` callback succeed, so a failed or corrupt
    download can never destroy an existing good file.
    """
    import time

    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    expected = _remote_size(url)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected is not None and have == expected:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as resp:
                if resp.status_code == 416:  # already complete
                    break
                resp.raise_for_status()
                mode = "ab" if (have and resp.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                done, last_print = have, time.time()
                with open(part, mode) as fh:
                    for block in resp.iter_content(chunk_size=chunk):
                        fh.write(block)
                        done += len(block)
                        if time.time() - last_print > 5:
                            total = f" / {expected / 1e6:.0f} MB" if expected else ""
                            log(f"    {done / 1e6:.0f} MB{total}")
                            last_print = time.time()
            if expected is None or part.stat().st_size == expected:
                break
            last_err = RuntimeError(f"incomplete: {part.stat().st_size} of {expected} bytes")
        except Exception as exc:  # network trouble: retry and resume
            last_err = exc
            log(f"    attempt {attempt}/{retries} failed: {exc}")
            time.sleep(min(2 * attempt, 10))
    else:
        raise DatasetDownloadError(
            f"Could not download {url}: {last_err}. Check your internet/firewall/proxy and re-run (progress is kept)."
        )
    if expected is not None and part.stat().st_size != expected:
        raise DatasetDownloadError(f"Downloaded size {part.stat().st_size} != expected {expected} for {url}")
    if verify is not None:
        try:
            verify(part)
        except Exception as exc:
            part.unlink(missing_ok=True)  # discard the bad download; the existing target (if any) is untouched
            raise DatasetDownloadError(f"Downloaded file from {url} is not a readable parquet file ({exc}).") from exc
    part.replace(target)
    return target


def local_raw_path(dest_dir: Path, rel_path: str) -> Path:
    """data/raw/train.parquet for remote 'data/train.parquet' (flat layout)."""
    return Path(dest_dir) / Path(rel_path).name


def download_dataset(
    dest_dir: Path,
    repo_id: str = HF_REPO_ID,
    files: Optional[Dict[str, str]] = None,
    force: bool = False,
    log: Log = print,
    url_template: str = HF_BASE_URL,
) -> Dict[str, Path]:
    """Download train/eval parquet files into ``dest_dir`` (flat) and verify them.

    A readable file already present is reused. An existing file that PyArrow cannot open is
    NEVER silently replaced: an error asks you to inspect or delete it (or pass ``force=True``).
    New downloads are verified before they replace anything.
    Returns ``{"train": Path, "eval": Path}``.
    """
    files = files or HF_FILES
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for split, rel in files.items():
        target = local_raw_path(dest_dir, rel)
        legacy = dest_dir / rel  # layout used by earlier versions: data/raw/data/train.parquet
        if not target.exists() and legacy.exists():
            target = legacy
        if target.exists() and target.stat().st_size > 0 and not force:
            try:
                info = verify_parquet(target)
                log(f"  {target.name} already present and readable ({info['rows']:,} rows) - skipping download")
                out[split] = target
                continue
            except Exception as exc:
                raise DatasetDownloadError(
                    f"{target} exists but cannot be opened as parquet ({exc}). It was NOT replaced. "
                    "If it is still being copied, wait and retry; if it is damaged, delete it yourself "
                    "or re-run with --force to download a fresh copy."
                ) from exc
        url = url_template.format(repo=repo_id, path=rel)
        log(f"  downloading {url}")
        got = _download_file(url, local_raw_path(dest_dir, rel), log, verify=verify_parquet)
        info = verify_parquet(got)
        log(f"  {got.name}: {got.stat().st_size / 1e6:.1f} MB, {info['rows']:,} rows - verified")
        out[split] = got
    return out


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
def _check_parquet_schema(path: Path) -> None:
    import pyarrow.parquet as pq

    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    if missing:
        raise SchemaError(f"{path.name} is missing expected columns: {missing}. Found: {sorted(names)}")


def select_series(
    parquet_paths: Iterable[Path],
    n_series: int,
    seed: int = 42,
    min_days: Optional[int] = None,
) -> pd.DataFrame:
    """Choose which (store_id, product_id) series to keep.

    Only series observed on at least ``min_days`` distinct dates (default: the
    maximum observed) are eligible, so every sampled series is complete.
    ``n_series <= 0`` keeps every eligible series.
    """
    import pyarrow.parquet as pq

    frames = []
    for p in parquet_paths:
        _check_parquet_schema(Path(p))
        frames.append(pq.read_table(p, columns=SERIES_KEYS + ["dt"]).to_pandas())
    keys = pd.concat(frames, ignore_index=True).drop_duplicates()
    counts = keys.groupby(SERIES_KEYS).size().rename("n_days").reset_index()
    threshold = int(counts["n_days"].max()) if min_days is None else int(min_days)
    eligible = counts[counts["n_days"] >= threshold]
    if eligible.empty:
        raise ValueError("No series satisfy the minimum number of days.")
    n_eligible = int(len(eligible))
    if n_series and n_series > 0 and n_series < len(eligible):
        eligible = eligible.sample(n=n_series, random_state=seed)
    out = eligible[SERIES_KEYS].sort_values(SERIES_KEYS).reset_index(drop=True)
    out.attrs["n_eligible"] = n_eligible
    out.attrs["required_days"] = threshold
    return out


def extract_sample(
    paths_by_split: Dict[str, Path],
    series_keys: pd.DataFrame,
    batch_size: int = 200_000,
    log: Log = print,
) -> pd.DataFrame:
    """Stream the parquet files and keep only rows of the selected series."""
    import pyarrow.parquet as pq

    parts = []
    for split, path in paths_by_split.items():
        pf = pq.ParquetFile(path)
        kept = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=REQUIRED_COLUMNS):
            chunk = batch.to_pandas()
            chunk = chunk.merge(series_keys, on=SERIES_KEYS, how="inner")
            if len(chunk):
                chunk["split_source"] = split
                parts.append(chunk)
                kept += len(chunk)
        log(f"  {split}: kept {kept:,} rows")
    if not parts:
        raise ValueError("No rows matched the selected series.")
    df = pd.concat(parts, ignore_index=True)
    # If a (series, date) appears in both files the later file ("eval") wins.
    df = df.drop_duplicates(SERIES_KEYS + ["dt"], keep="last")
    return df.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True)


def build_sample(
    paths_by_split: Dict[str, Path],
    out_file: Path,
    n_series: int = 500,
    seed: int = 42,
    log: Log = print,
) -> Path:
    """Create the modelling sample parquet + manifest next to it."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    log(f"Selecting {n_series if n_series > 0 else 'all'} series (seed={seed}) ...")
    keys = select_series(paths_by_split.values(), n_series=n_series, seed=seed)
    log(f"  selected {len(keys):,} series")
    log("Extracting rows ...")
    df = extract_sample(paths_by_split, keys, log=log)
    df.to_parquet(out_file, index=False)
    import hashlib

    import pyarrow.parquet as pq

    manifest = {
        "synthetic": False,
        "source": HF_REPO_ID,
        "n_series_eligible_complete": keys.attrs.get("n_eligible"),
        "days_required_per_series": keys.attrs.get("required_days"),
        "series_keys_sha256": hashlib.sha256(keys.to_csv(index=False).encode()).hexdigest(),
        "raw_files": {
            k: {"name": v.name, "size_bytes": int(v.stat().st_size), "rows": int(pq.ParquetFile(v).metadata.num_rows)}
            for k, v in paths_by_split.items()
        },
        "split_source_rows": {str(k): int(v) for k, v in df["split_source"].value_counts().items()},
        "n_series": int(len(keys)),
        "seed": int(seed),
        "rows": int(len(df)),
        "date_min": str(pd.to_datetime(df["dt"]).min().date()),
        "date_max": str(pd.to_datetime(df["dt"]).max().date()),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {k: str(v.name) for k, v in paths_by_split.items()},
    }
    manifest_path_for(out_file).write_text(json.dumps(manifest, indent=2))
    log(f"Wrote {out_file} ({len(df):,} rows)")
    return out_file


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_sample(path: Path) -> pd.DataFrame:
    """Load the sample parquet created by :func:`build_sample`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Sample file not found: {path}\n"
            "Run `python scripts/download_data.py` first (or `python scripts/make_synthetic_data.py` "
            "for a development-only synthetic file)."
        )
    return pd.read_parquet(path)


def read_manifest(sample_file: Path) -> dict:
    """Return the manifest dict for a sample file ({} when missing)."""
    mp = manifest_path_for(Path(sample_file))
    if mp.exists():
        try:
            return json.loads(mp.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


if __name__ == "__main__":  # pragma: no cover
    print("Use scripts/download_data.py", file=sys.stderr)
