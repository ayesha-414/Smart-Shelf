"""Download FreshRetailNet-50K and build the modelling sample (no inspection report).

    python scripts/download_data.py --n-series 500

Prefer scripts/fetch_and_inspect.py, which also verifies and inspects the files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_paths  # noqa: E402
from src.data.load_data import DatasetDownloadError, SchemaError, build_sample, download_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-series", type=int, default=500, help="series to sample (0 = all complete series)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    paths = get_paths().ensure()
    try:
        files = download_dataset(paths.data_raw, force=args.force)
        build_sample(files, paths.sample_file, n_series=args.n_series, seed=args.seed)
    except (DatasetDownloadError, SchemaError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print("\nNext: python scripts/run_pipeline.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
