"""Synthetic data generator - DEVELOPMENT AND TESTING ONLY.

This produces a file with exactly the FreshRetailNet-50K columns so the whole
pipeline and dashboard can be exercised without network access. It is **not**
real retail data: any metric computed from it says nothing about real-world
performance. The manifest written next to the file carries ``"synthetic": true``
and the dashboard shows a warning banner whenever that flag is set.

Mechanics (simple on purpose): hourly latent demand follows a two-peak daily
profile; a daily stock capacity with day-to-day persistence caps cumulative
sales; hours after the stock is exhausted are marked out-of-stock (1) and sell 0.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import REQUIRED_COLUMNS, manifest_path_for


def make_synthetic_sample(
    n_stores: int = 6,
    n_products: int = 8,
    n_days: int = 97,
    n_cities: int = 2,
    seed: int = 7,
    start: str = "2024-03-01",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hrs = np.arange(24)
    prof = 0.02 + np.exp(-0.5 * ((hrs - 9) / 1.8) ** 2) + 1.1 * np.exp(-0.5 * ((hrs - 18) / 2.2) ** 2)
    prof[:6] *= 0.1
    prof[22:] *= 0.2
    prof = prof / prof.sum()
    dow_eff = np.array([0.95, 0.95, 0.97, 1.0, 1.08, 1.22, 1.15])
    dates = pd.date_range(start, periods=n_days, freq="D")

    # weather per (city, day)
    weather = {}
    for c in range(n_cities):
        t = np.arange(n_days)
        weather[c] = pd.DataFrame(
            {
                "precpt": np.where(rng.random(n_days) < 0.3, rng.exponential(4.0, n_days), 0.0),
                "avg_temperature": 18 + 8 * np.sin(2 * np.pi * t / 120) + rng.normal(0, 1.5, n_days),
                "avg_humidity": np.clip(rng.normal(65, 10, n_days), 20, 100),
                "avg_wind_level": np.clip(rng.normal(2.5, 0.8, n_days), 0, 8),
            }
        )
    holidays = {20, 21, 45, 70}

    rows = []
    for s in range(n_stores):
        store_id = 100 + s
        city_id = s % n_cities
        for p in range(n_products):
            product_id = 2000 + p
            base = float(np.exp(rng.normal(np.log(3.0), 0.6)))
            cap_base = base * rng.uniform(1.1, 1.8)
            mult = 1.0
            for d, dt in enumerate(dates):
                disc = rng.choice([1.0, 0.9, 0.85], p=[0.8, 0.12, 0.08])
                act = int(rng.random() < 0.1)
                hol = int(d in holidays)
                latent_day = (
                    base * dow_eff[dt.dayofweek] * (1 + 0.002 * d) * (1 + (1 - disc) * 3 + 0.1 * act + 0.15 * hol)
                )
                latent_day *= float(np.exp(rng.normal(0, 0.12)))
                hourly = latent_day * prof * np.exp(rng.normal(0, 0.15, 24))
                mult = 0.85 * mult + 0.15 * float(np.clip(rng.normal(1.0, 0.25), 0.4, 1.6))
                cap = cap_base * mult
                cum = np.cumsum(hourly)
                prev = np.concatenate([[0.0], cum[:-1]])
                sold = np.minimum(cum, cap) - np.minimum(prev, cap)
                oos = (prev >= cap).astype(int)
                w = weather[city_id].iloc[d]
                rows.append(
                    {
                        "city_id": city_id,
                        "store_id": store_id,
                        "management_group_id": 1,
                        "first_category_id": p % 3,
                        "second_category_id": 10 + p % 4,
                        "third_category_id": 100 + p,
                        "product_id": product_id,
                        "dt": dt.strftime("%Y-%m-%d"),
                        "sale_amount": float(sold.sum()),
                        "hours_sale": [float(x) for x in sold],
                        "stock_hour6_22_cnt": int(oos[6:22].sum()),
                        "hours_stock_status": [int(x) for x in oos],
                        "discount": float(disc),
                        "holiday_flag": hol,
                        "activity_flag": act,
                        "precpt": float(w["precpt"]),
                        "avg_temperature": float(w["avg_temperature"]),
                        "avg_humidity": float(w["avg_humidity"]),
                        "avg_wind_level": float(w["avg_wind_level"]),
                        "split_source": "train" if d < n_days - 7 else "eval",
                    }
                )
    df = pd.DataFrame(rows)
    return df[REQUIRED_COLUMNS + ["split_source"]]


def write_synthetic(out_file: Path, **kwargs) -> Path:
    """Write the synthetic sample + a manifest flagged ``synthetic: true``."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_sample(**kwargs)
    df.to_parquet(out_file, index=False)
    manifest = {
        "synthetic": True,
        "source": "SmartShelf synthetic generator (NOT real data)",
        "n_series": int(df[["store_id", "product_id"]].drop_duplicates().shape[0]),
        "rows": int(len(df)),
        "date_min": str(df["dt"].min()),
        "date_max": str(df["dt"].max()),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path_for(out_file).write_text(json.dumps(manifest, indent=2))
    return out_file
