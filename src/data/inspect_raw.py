"""Memory-light inspection of the raw FreshRetailNet-50K parquet files.

Reads in batches and aggregates, so the 4.5M-row training file never has to fit
in memory. Everything reported is computed from the files; nothing is assumed.
The result is a JSON-serialisable dict that is also written to
``data/raw/inspection_report.json`` so it can be pasted back for review.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from config.settings import REQUIRED_COLUMNS, SERIES_KEYS
from src.data.preprocess import detect_stockout_encoding, hours_matrix

Log = Callable[[str], None]
NUMERIC_SUMMARY = ["sale_amount", "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag",
                   "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]


def _file_report(path: Path, split: str, log: Log, batch_size: int = 250_000) -> dict:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    rep: dict = {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "rows": int(pf.metadata.num_rows),
        "dtypes": {f.name: str(f.type) for f in schema},
        "missing_expected_columns": [c for c in REQUIRED_COLUMNS if c not in schema.names],
        "unexpected_columns": [c for c in schema.names if c not in REQUIRED_COLUMNS],
    }
    if rep["missing_expected_columns"]:
        return rep

    scalar_cols = [c for c in REQUIRED_COLUMNS if c not in ("hours_sale", "hours_stock_status")]
    nulls = {c: 0 for c in REQUIRED_COLUMNS}
    mins: Dict[str, float] = {}
    maxs: Dict[str, float] = {}
    sums = {c: 0.0 for c in NUMERIC_SUMMARY}
    n_seen = 0
    so_rows = 0
    zero_sales = 0
    cnt_hist: Dict[int, int] = {}
    dt_min = dt_max = None
    bad_dates = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=scalar_cols):
        t = batch
        n_seen += t.num_rows
        for c in scalar_cols:
            nulls[c] += int(t.column(c).null_count)
        for c in NUMERIC_SUMMARY:
            col = t.column(c)
            mn, mx = pc.min(col).as_py(), pc.max(col).as_py()
            if mn is not None:
                mins[c] = mn if c not in mins else min(mins[c], mn)
                maxs[c] = mx if c not in maxs else max(maxs[c], mx)
            sums[c] += float(pc.sum(col).as_py() or 0.0)
        cnt = t.column("stock_hour6_22_cnt")
        so_rows += int(pc.sum(pc.cast(pc.greater(cnt, 0), "int64")).as_py() or 0)
        zero_sales += int(pc.sum(pc.cast(pc.equal(t.column("sale_amount"), 0), "int64")).as_py() or 0)
        vc = pc.value_counts(cnt).to_pylist()
        for d in vc:
            if d["values"] is not None:
                cnt_hist[int(d["values"])] = cnt_hist.get(int(d["values"]), 0) + int(d["counts"])
        dts = pd.to_datetime(t.column("dt").to_pandas(), errors="coerce").dropna()
        bad_dates += int(t.num_rows - len(dts))
        if len(dts):
            lo, hi = dts.min(), dts.max()
            dt_min = lo if dt_min is None or lo < dt_min else dt_min
            dt_max = hi if dt_max is None or hi > dt_max else dt_max
    rep.update(
        {
            "null_counts": {k: v for k, v in nulls.items() if v},
            "unparsable_dates": bad_dates,
            "dt_min": str(dt_min.date()) if dt_min is not None else None,
            "dt_max": str(dt_max.date()) if dt_max is not None else None,
            "stockout_row_rate_(cnt>0)": so_rows / max(n_seen, 1),
            "zero_sales_row_rate": zero_sales / max(n_seen, 1),
            "stock_hour6_22_cnt_distribution": {str(k): v for k, v in sorted(cnt_hist.items())},
            "value_ranges": {c: [mins.get(c), maxs.get(c), sums[c] / max(n_seen, 1)] for c in NUMERIC_SUMMARY},
            "value_ranges_note": "[min, max, mean]",
        }
    )
    log(f"  {split}: {rep['rows']:,} rows, dates {rep['dt_min']} .. {rep['dt_max']}, stockout rate {rep['stockout_row_rate_(cnt>0)']:.1%}")
    return rep


def _read_keys(path: Path, split: str) -> pd.DataFrame:
    """Read store_id, product_id, dt compactly (dates dictionary-encoded, then parsed once)."""
    import pyarrow as pa

    t = pq.read_table(path, columns=SERIES_KEYS + ["dt"])
    dt = t.column("dt").combine_chunks()
    if pa.types.is_string(dt.type) or pa.types.is_large_string(dt.type):
        enc = dt.dictionary_encode()
        cats = pd.to_datetime(pd.Series(enc.dictionary.to_pylist()), errors="coerce")
        dates = pd.DatetimeIndex(cats.to_numpy()).take(enc.indices.fill_null(0).to_numpy(zero_copy_only=False))
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(dt.to_pandas(), errors="coerce"))
    df = pd.DataFrame(
        {
            "store_id": t.column("store_id").to_numpy(),
            "product_id": t.column("product_id").to_numpy(),
            "dt": dates,
        }
    )
    df["split"] = split
    return df


def _array_report(path: Path, n_rows: int = 200_000) -> dict:
    """Check the two hourly array columns on the first ``n_rows`` rows."""
    pf = pq.ParquetFile(path)
    batch = next(pf.iter_batches(batch_size=n_rows, columns=["sale_amount", "stock_hour6_22_cnt", "hours_sale", "hours_stock_status"]))
    df = batch.to_pandas()
    lens_s = df["hours_sale"].map(lambda v: -1 if v is None else len(v))
    lens_k = df["hours_stock_status"].map(lambda v: -1 if v is None else len(v))
    sale = hours_matrix(df["hours_sale"])
    stock = hours_matrix(df["hours_stock_status"])
    enc = detect_stockout_encoding(df["stock_hour6_22_cnt"].to_numpy(dtype=float), stock)
    ok = ~np.isnan(sale).any(axis=1)
    rel = np.abs(np.nansum(sale, axis=1) - df["sale_amount"].to_numpy()) / np.maximum(df["sale_amount"].to_numpy(), 1e-9)
    vals = pd.unique(stock[~np.isnan(stock)])
    return {
        "rows_checked": int(len(df)),
        "hours_sale_length_counts": lens_s.value_counts().to_dict(),
        "hours_stock_status_length_counts": lens_k.value_counts().to_dict(),
        "hours_stock_status_distinct_values": sorted(float(v) for v in vals)[:10],
        "stockout_encoding_check": enc,
        "hours_sale_sum_matches_sale_amount_(1%)": float((rel[ok] <= 0.01).mean()) if ok.any() else None,
    }


def inspect_files(paths: Dict[str, Path], log: Log = print) -> dict:
    """Inspect every file in ``paths`` ({'train': Path, 'eval': Path})."""
    report: dict = {"files": {}}
    for split, p in paths.items():
        log(f"Inspecting {split} ({Path(p).name}) ...")
        report["files"][split] = _file_report(Path(p), split, log)
    ok_files = {k: Path(p) for k, p in paths.items() if not report["files"][k].get("missing_expected_columns")}
    if ok_files:
        first = next(iter(ok_files.values()))
        log("Checking hourly array columns on the first 200,000 rows ...")
        report["hourly_arrays"] = _array_report(first)

        log("Checking series coverage across files ...")
        keys = pd.concat([_read_keys(p, split) for split, p in ok_files.items()], ignore_index=True)
        dup_total = int(keys.duplicated(SERIES_KEYS + ["dt"]).sum())
        per = keys.drop_duplicates(SERIES_KEYS + ["dt"]).groupby(SERIES_KEYS).size()
        cov = {
            "n_series_total": int(len(per)),
            "days_per_series_min_median_max": [int(per.min()), int(per.median()), int(per.max())],
            "series_with_max_days": int((per == per.max()).sum()),
            "duplicate_series_day_rows_across_files": dup_total,
            "n_stores": int(keys["store_id"].nunique()),
            "n_products": int(keys["product_id"].nunique()),
        }
        if {"train", "eval"} <= set(ok_files):
            tr = keys[keys["split"] == "train"]
            ev = keys[keys["split"] == "eval"]
            tr_series = set(map(tuple, tr[SERIES_KEYS].drop_duplicates().to_numpy()))
            ev_series = set(map(tuple, ev[SERIES_KEYS].drop_duplicates().to_numpy()))
            cov["eval_series_also_in_train_share"] = len(tr_series & ev_series) / max(len(ev_series), 1)
            tr_d, ev_d = tr["dt"].dropna().unique(), ev["dt"].dropna().unique()
            cov["train_dates"] = [str(pd.Timestamp(tr_d.min()).date()), str(pd.Timestamp(tr_d.max()).date())]
            cov["eval_dates"] = [str(pd.Timestamp(ev_d.min()).date()), str(pd.Timestamp(ev_d.max()).date())]
            cov["eval_dates_overlap_train_dates"] = bool(set(tr_d) & set(ev_d))
        report["coverage"] = cov
    return report


def print_report(rep: dict, log: Log = print) -> None:
    """Short human-readable summary of :func:`inspect_files` output."""
    for split, f in rep["files"].items():
        log(f"\n[{split}] {f['file']}  {f['size_mb']} MB  {f['rows']:,} rows")
        if f["missing_expected_columns"]:
            log(f"   MISSING COLUMNS: {f['missing_expected_columns']}")
            continue
        log(f"   unexpected extra columns: {f['unexpected_columns'] or 'none'}")
        log(f"   null counts: {f['null_counts'] or 'none'}")
        log(f"   dates: {f['dt_min']} .. {f['dt_max']}   stockout-row rate: {f['stockout_row_rate_(cnt>0)']:.2%}")
    if "hourly_arrays" in rep:
        a = rep["hourly_arrays"]
        e = a["stockout_encoding_check"]
        log("\n[hourly arrays]")
        log(f"   lengths: sales {a['hours_sale_length_counts']}, stock {a['hours_stock_status_length_counts']}")
        log(f"   stock-status values: {a['hours_stock_status_distinct_values']}")
        log(f"   encoding verified: {e.get('verified')}  best: {e.get('best')}")
        log(f"   hourly sales sum matches daily sale_amount: {a['hours_sale_sum_matches_sale_amount_(1%)']}")
    if "coverage" in rep:
        log(f"\n[coverage] {rep['coverage']}")
