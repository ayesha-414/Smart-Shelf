"""Central configuration for SmartShelf.

Everything that might need changing (paths, dataset identifiers, model
settings, business assumptions) lives here so that no other module contains
hard-coded local paths or "magic numbers".

Paths
-----
All data / model / output folders are resolved relative to the project root.
Set the environment variable ``SMARTSHELF_HOME`` to relocate them (the test
suite uses this to work inside a temporary directory).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Dataset identifiers (verified from the public dataset card)
# --------------------------------------------------------------------------
HF_REPO_ID = "Dingdong-Inc/FreshRetailNet-50K"
HF_FILES = {"train": "data/train.parquet", "eval": "data/eval.parquet"}

SERIES_KEYS = ["store_id", "product_id"]

# Columns published on the dataset card. The pipeline refuses to run when any
# of them is missing (see src.data.preprocess.validate_schema).
REQUIRED_COLUMNS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]

RISK_LEVELS = ["Low", "Medium", "High"]
PRIORITY_LEVELS = ["Low", "Medium", "High"]


@dataclass(frozen=True)
class Paths:
    """Resolved folder / file locations."""

    base: Path

    @property
    def data_raw(self) -> Path:
        return self.base / "data" / "raw"

    @property
    def data_samples(self) -> Path:
        return self.base / "data" / "samples"

    @property
    def data_processed(self) -> Path:
        return self.base / "data" / "processed"

    @property
    def models(self) -> Path:
        return self.base / "models"

    @property
    def outputs(self) -> Path:
        return self.base / "outputs"

    @property
    def sample_file(self) -> Path:
        """The REAL-data modelling sample."""
        return self.data_samples / "freshretail_sample.parquet"

    @property
    def synthetic_file(self) -> Path:
        """Synthetic development sample - kept separate so it can never replace the real sample."""
        return self.data_samples / "synthetic_sample.parquet"

    def ensure(self) -> "Paths":
        for p in (self.data_raw, self.data_samples, self.data_processed, self.models, self.outputs):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    """Return the active :class:`Paths` (re-reads ``SMARTSHELF_HOME`` each call)."""
    base = Path(os.environ.get("SMARTSHELF_HOME", PROJECT_ROOT)).resolve()
    return Paths(base)


def manifest_path_for(sample_file: Path) -> Path:
    """Manifest JSON that sits next to a sample parquet file."""
    sample_file = Path(sample_file)
    return sample_file.with_suffix(".manifest.json")


@dataclass(frozen=True)
class PipelineConfig:
    """All tunable modelling settings and *business assumptions*.

    Values marked ASSUMPTION are NOT observed in the dataset (it has no
    inventory, lead-time or safety-stock fields). They are user-configurable
    and every output that depends on them is labelled accordingly.
    """

    random_state: int = 42

    # ---- chronological splitting -------------------------------------
    # Preferred mode: the TEST set is the official evaluation period (rows whose label day
    # lies in the dataset's "eval" file); validation = the last `val_days` label dates before it.
    use_official_eval_split: bool = True
    val_days: int = 14
    # Fallback (only if the data has no "eval" rows): proportional split by date.
    train_frac: float = 0.60
    val_frac: float = 0.20  # remainder is the untouched test set

    # ---- stockout target ---------------------------------------------
    # Target = "any out-of-stock hour (06:00-22:00) in the next `horizon_days`".
    horizon_days: int = 1
    days_since_cap: int = 30
    # Priority class derived from next-day out-of-stock hours (06-22 window):
    # 0 -> none, 1 -> 1..(high_hours-1), 2 -> >= high_hours.   (derived label)
    severity_high_hours: int = 5
    f_beta: float = 2.0  # beta>1 weights recall more than precision

    logreg_c_grid: tuple = (0.01, 0.1, 1.0, 10.0)
    # None keeps predicted probabilities close to calibrated (stockout prevalence is ~40-45%, so the
    # classes are only mildly imbalanced). Use "balanced" to re-weight classes instead.
    logreg_class_weight: Optional[str] = None
    risk_medium_factor: float = 0.5  # Medium risk if p >= factor * threshold

    # ---- decision tree -----------------------------------------------
    tree_depth_grid: tuple = (3, 4, 5, 6, 8)
    tree_min_samples_leaf: int = 50
    tree_class_weight: Optional[str] = "balanced"

    # ---- demand forecasting ------------------------------------------
    forecast_horizon: int = 7
    forecast_min_train_days: int = 28
    forecast_eval_series: int = 1000  # evaluate up to this many series (all of a 500-series sample)
    forecast_methods: tuple = (
        "naive",
        "seasonal_naive",
        "moving_average",
        "exp_smoothing",
        "holt_winters",
        "arima",
    )
    forecast_max_primary_series: int = 1000  # others use moving_average
    n_jobs: int = 1

    # ---- restocking engine (heuristic weights; not learned) ----------
    weight_probability: float = 0.60
    weight_demand: float = 0.20
    weight_recent_stockouts: float = 0.20
    score_high: float = 0.55
    score_medium: float = 0.30
    # ASSUMPTIONS (no supplier data in the dataset):
    lead_time_days: float = 2.0
    safety_factor: float = 0.20
