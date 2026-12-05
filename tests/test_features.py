import numpy as np
import pandas as pd

from config.settings import SERIES_KEYS, PipelineConfig
from src.data.features import FEATURE_COLUMNS, build_features, chronological_split, priority_from_hours, scoring_frame


def test_target_matches_next_day_label(prep, feats):
    d = prep.daily.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True)
    nxt = d.groupby(SERIES_KEYS)["stockout_flag"].shift(-1)
    f = feats.reset_index(drop=True)
    lab = f["has_target"].to_numpy()
    assert np.array_equal(f.loc[lab, "y_stockout"].to_numpy(), nxt[lab].to_numpy())


def test_last_day_of_each_series_has_no_target(feats):
    last = feats[feats["dt"] == feats["dt"].max()]
    assert (~last["has_target"]).all() and last["y_stockout"].isna().all()


def test_features_do_not_use_future(prep):
    """Changing a FUTURE day must not change features of earlier days."""
    d = prep.daily.copy()
    f1 = build_features(d)
    key = d[SERIES_KEYS].iloc[0]
    cutoff = d["dt"].max() - pd.Timedelta(days=10)
    mask = (d["store_id"] == key["store_id"]) & (d["product_id"] == key["product_id"]) & (d["dt"] > cutoff)
    d2 = d.copy()
    d2.loc[mask, "sale_amount"] = 999.0
    d2.loc[mask, "stock_hour6_22_cnt"] = 16
    d2.loc[mask, "stockout_flag"] = 1
    f2 = build_features(d2)
    a = f1[(f1["dt"] <= cutoff)][FEATURE_COLUMNS].reset_index(drop=True)
    b = f2[(f2["dt"] <= cutoff)][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_chronological_split_is_ordered_and_embargoed(feats):
    cfg = PipelineConfig()
    sp, bounds = chronological_split(feats, cfg)
    assert bounds["mode"] == "official_eval"
    assert sp["train"]["dt"].max() < sp["val"]["dt"].min() < sp["val"]["dt"].max() < sp["test"]["dt"].min()
    gap = (sp["val"]["dt"].min() - sp["train"]["dt"].max()).days
    assert gap > cfg.horizon_days  # embargo leaves at least one unused day
    assert {"train", "val", "test", "test_label_days", "mode"} <= set(bounds)


def _real_calendar_feats(h=1):
    """Synthetic data laid out on the REAL calendar: train 2024-03-28..06-25 (90 d), eval 06-26..07-02 (7 d)."""
    import dataclasses

    from src.data.preprocess import preprocess
    from src.data.synthetic import make_synthetic_sample

    d = preprocess(make_synthetic_sample(n_stores=3, n_products=4, n_days=97, start="2024-03-28", seed=1)).daily
    cfg = dataclasses.replace(PipelineConfig(), horizon_days=h)
    return d, cfg, build_features(d, cfg)


def test_test_set_is_exactly_the_official_evaluation_period():
    d, cfg, f = _real_calendar_feats(h=1)
    assert d[d.split_source == "eval"]["dt"].min() == pd.Timestamp("2024-06-26")
    sp, b = chronological_split(f, cfg)
    assert b["test_label_days"] == ["2024-06-26", "2024-07-02"]
    t = sp["test"]
    # every test label day is an official evaluation day, and every official day is covered
    label_days = set(t["dt"] + pd.Timedelta(days=1))
    assert label_days == set(pd.date_range("2024-06-26", "2024-07-02"))
    # nothing in train/val has a label day inside the official evaluation period
    for name in ("train", "val"):
        assert (sp[name]["dt"] + pd.Timedelta(days=cfg.horizon_days)).max() < pd.Timestamp("2024-06-26")


def test_split_has_no_label_overlap_for_multi_day_horizon():
    d, cfg, f = _real_calendar_feats(h=3)
    sp, b = chronological_split(f, cfg)
    h = pd.Timedelta(days=3)
    ev = pd.Timestamp("2024-06-26")
    assert (sp["train"]["dt"] + h).max() < sp["val"]["dt"].min()      # train labels end before validation features
    assert (sp["val"]["dt"] + h).max() < ev                           # validation labels end before the eval period
    assert sp["test"]["dt"].min() >= ev - pd.Timedelta(days=1)         # test windows lie inside the eval period
    assert (sp["test"]["dt"] + h).max() <= pd.Timestamp("2024-07-02")


def test_split_falls_back_to_proportional_without_eval_rows(feats):
    f = feats.assign(split_source="unknown")
    sp, b = chronological_split(f, PipelineConfig())
    assert b["mode"] == "proportional" and sp["train"]["dt"].max() < sp["val"]["dt"].min() < sp["test"]["dt"].min()


def test_priority_classes():
    p = priority_from_hours(np.array([0, 1, 4, 5, 16, np.nan]), 5)
    assert p[:5].tolist() == [0, 1, 1, 2, 2] and np.isnan(p[5])


def test_scoring_frame_is_latest_day(feats):
    s = scoring_frame(feats)
    assert s["dt"].nunique() == 1 and len(s) == feats[SERIES_KEYS].drop_duplicates().shape[0]
