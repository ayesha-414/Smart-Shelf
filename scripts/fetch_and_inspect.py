"""Verify and inspect the FreshRetailNet-50K parquet files you already have.

    python scripts/fetch_and_inspect.py                  # inspect only (never downloads)
    python scripts/fetch_and_inspect.py --build-sample   # ... then write the 500-series sample
    python scripts/fetch_and_inspect.py --build-sample --run-pipeline   # ... then train all models
    python scripts/fetch_and_inspect.py --download       # only if the files are MISSING

It looks for data/raw/train.parquet and data/raw/eval.parquet (it also accepts the older
data/raw/data/ folder). Your dataset files are opened read-only: this script never
overwrites or deletes them. The only file it writes in data/raw/ is inspection_report.json.
No synthetic data is used. Nothing is downloaded unless you pass --download AND a file is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_paths  # noqa: E402


def find_raw_files(raw_dir: Path) -> dict:
    """Locate train/eval parquet files (flat layout first, then raw/data/)."""
    found = {}
    for split in ("train", "eval"):
        for cand in (raw_dir / f"{split}.parquet", raw_dir / "data" / f"{split}.parquet"):
            if cand.exists() and cand.stat().st_size > 0:
                found[split] = cand
                break
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download missing files (never replaces existing ones)")
    ap.add_argument("--build-sample", action="store_true", help="also create data/samples/freshretail_sample.parquet")
    ap.add_argument("--n-series", type=int, default=500, help="series in the sample (0 = all complete series)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-pipeline", action="store_true", help="after sampling, train and evaluate all models")
    args = ap.parse_args()

    paths = get_paths().ensure()
    files = find_raw_files(paths.data_raw)
    print(f"Looking in: {paths.data_raw}")
    missing = [s for s in ("train", "eval") if s not in files]

    if missing and args.download:
        try:
            from src.data.load_data import download_dataset

            print(f"Missing {missing}: downloading only what is absent ...")
            downloaded = download_dataset(paths.data_raw, force=False)
            files = {**downloaded, **files}
            missing = [s for s in ("train", "eval") if s not in files]
        except ImportError:
            print("ERROR: this project copy has an older src/data/load_data.py without download support.", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"\nERROR: {exc}", file=sys.stderr)
            return 1
    if missing:
        print(
            f"\nERROR: missing {', '.join(m + '.parquet' for m in missing)} in {paths.data_raw}\n"
            "Place the files there (train.parquet and eval.parquet), or run with --download.",
            file=sys.stderr,
        )
        return 1

    try:
        import pyarrow.parquet as pq

        from src.data.inspect_raw import inspect_files, print_report

        print("\nStep 1 - verify the files open (read-only)")
        for split, p in files.items():
            md = pq.ParquetFile(p).metadata
            print(f"  {split}: {p.name}  {p.stat().st_size / 1e6:.1f} MB  {md.num_rows:,} rows  {md.num_columns} columns - OK")

        print("\nStep 2 - inspect")
        rep = inspect_files(files)
        print_report(rep)
        out = paths.data_raw / "inspection_report.json"
        out.write_text(json.dumps(rep, indent=2, default=str))
        print(f"\nSaved {out}")
        bad = [k for k, f in rep["files"].items() if f["missing_expected_columns"]]
        if bad:
            print(f"\nERROR: {bad} lack expected columns. Send me inspection_report.json.", file=sys.stderr)
            return 2

        if args.build_sample or args.run_pipeline:
            from src.data.load_data import build_sample

            print("\nStep 3 - build the modelling sample (raw files untouched)")
            build_sample(files, paths.sample_file, n_series=args.n_series, seed=args.seed)
        if args.run_pipeline:
            from src.pipeline import run_pipeline

            print("\nStep 4 - train and evaluate")
            run_pipeline(paths.sample_file)
    except Exception as exc:  # readable message instead of a traceback wall
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Send me this message together with data/raw/inspection_report.json (if it was created).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
