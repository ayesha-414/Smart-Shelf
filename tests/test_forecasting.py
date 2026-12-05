import dataclasses

import numpy as np
import pytest

from config.settings import PipelineConfig
from src.forecasting import baseline
from src.forecasting.demand_model import METHODS, evaluate_methods, forecast_all, forecast_series


def test_baselines():
    h = np.arange(1.0, 15.0)
    assert baseline.naive(h, 3).tolist() == [14.0] * 3
    assert baseline.moving_average(h, 2, window=7).tolist() == [np.mean(h[-7:])] * 2
    assert baseline.seasonal_naive(h, 9).tolist() == list(h[-7:]) + list(h[-7:][:2])


@pytest.mark.parametrize("method", list(METHODS))
def test_every_method_returns_valid_forecast(method):
    rng = np.random.default_rng(0)
    h = 5 + np.sin(np.arange(60) * 2 * np.pi / 7) + rng.normal(0, 0.2, 60)
    fc, ok = forecast_series(method, h, 7)
    assert fc.shape == (7,) and np.all(np.isfinite(fc)) and (fc >= 0).all() and ok


def test_short_or_constant_series_do_not_crash():
    for h in (np.array([3.0]), np.zeros(30), np.full(30, 2.0)):
        for m in METHODS:
            fc, _ = forecast_series(m, h, 7)
            assert fc.shape == (7,) and np.all(np.isfinite(fc))


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        forecast_series("magic", np.ones(20), 3)


def test_evaluation_selects_by_validation_not_test(prep):
    cfg = dataclasses.replace(PipelineConfig(), forecast_eval_series=10, forecast_methods=("naive", "moving_average", "holt_winters"))
    res = evaluate_methods(prep.daily, cfg, log=lambda *_: None)
    val = {m: res["metrics"]["validation"][m]["mae"] for m in res["methods"]}
    assert res["best_method"] == min(val, key=val.get)
    assert res["windows"]["validation"][1] < res["windows"]["test"][0]


def test_evaluation_requires_enough_history(prep):
    short = prep.daily[prep.daily["dt"] < prep.daily["dt"].min() + np.timedelta64(20, "D")]
    with pytest.raises(ValueError):
        evaluate_methods(short, PipelineConfig(), log=lambda *_: None)


def test_forecast_all_shape(prep):
    cfg = PipelineConfig()
    fc = forecast_all(prep.daily, "moving_average", cfg, log=lambda *_: None)
    n_series = prep.daily[["store_id", "product_id"]].drop_duplicates().shape[0]
    assert len(fc) == n_series * cfg.forecast_horizon
    assert fc["date"].min() > prep.daily["dt"].max() and (fc["forecast"] >= 0).all()
