"""Train every model and write all artefacts used by the dashboard.

    python scripts/run_pipeline.py                 # uses data/samples/freshretail_sample.parquet
    python scripts/run_pipeline.py --sample path   # custom sample file
    python scripts/run_pipeline.py --n-jobs -1     # parallel forecasting
    (synthetic samples are refused unless you pass --allow-synthetic)
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import PipelineConfig  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, default=None, help="sample parquet (default: data/samples/...)")
    ap.add_argument("--horizon-days", type=int, default=PipelineConfig.horizon_days, help="stockout horizon in days")
    ap.add_argument("--forecast-eval-series", type=int, default=PipelineConfig.forecast_eval_series)
    ap.add_argument("--n-jobs", type=int, default=1, help="parallel jobs for forecasting (-1 = all cores)")
    ap.add_argument("--allow-synthetic", action="store_true", help="permit a synthetic sample (software testing only)")
    args = ap.parse_args()
    cfg = dataclasses.replace(
        PipelineConfig(),
        horizon_days=args.horizon_days,
        forecast_eval_series=args.forecast_eval_series,
        n_jobs=args.n_jobs,
    )
    try:
        run_pipeline(args.sample, cfg, allow_synthetic=args.allow_synthetic)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
