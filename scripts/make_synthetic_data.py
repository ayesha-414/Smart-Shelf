"""Create a SYNTHETIC development sample (not real data) for offline software testing.

    python scripts/make_synthetic_data.py

Writes data/samples/synthetic_sample.parquet (never the real freshretail_sample.parquet) with the
real column schema and a manifest flagged ``synthetic: true``. To run the pipeline on it you must pass
``--allow-synthetic``; note that this OVERWRITES outputs/ and models/, so re-run the real pipeline after.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_paths  # noqa: E402
from src.data.synthetic import write_synthetic  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores", type=int, default=6)
    ap.add_argument("--products", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    paths = get_paths().ensure()
    out = write_synthetic(paths.synthetic_file, n_stores=args.stores, n_products=args.products, seed=args.seed)
    print(f"Wrote SYNTHETIC sample to {out} - for software testing only, not real data.")
    print("Run on it (overwrites outputs/): python scripts/run_pipeline.py --sample data/samples/synthetic_sample.parquet --allow-synthetic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
