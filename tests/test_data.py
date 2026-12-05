import numpy as np
import pandas as pd
import pytest

from config.settings import REQUIRED_COLUMNS
from src.data.load_data import SchemaError
from src.data.preprocess import detect_stockout_encoding, hours_matrix, preprocess, validate_schema


def test_validate_schema_reports_missing(raw):
    with pytest.raises(SchemaError) as e:
        validate_schema(raw.drop(columns=["stock_hour6_22_cnt", "discount"]))
    assert "stock_hour6_22_cnt" in str(e.value) and "discount" in str(e.value)


def test_preprocess_basic(prep, raw):
    d = prep.daily
    assert len(d) == len(raw)
    assert d["stockout_flag"].isin([0, 1]).all()
    assert ((d["stock_hour6_22_cnt"] > 0).astype(int) == d["stockout_flag"]).all()
    assert prep.quality["stockout_encoding_check"]["verified"]
    assert "hours_sale" not in d.columns
    assert len(prep.hourly_profile) == 24


def test_preprocess_removes_duplicates_and_negative_sales(raw):
    bad = pd.concat([raw, raw.iloc[:5]], ignore_index=True)
    bad.loc[0, "sale_amount"] = -3.0
    res = preprocess(bad)
    # row 0 is invalid (negative) and dropped first, so its untouched copy survives: 4 true duplicates remain
    assert res.quality["duplicate_rows_removed"] == 4
    assert res.quality["negative_sale_amount_rows"] == 1
    assert (res.daily["sale_amount"] >= 0).all()


def test_missing_weather_is_imputed_and_counted(raw):
    bad = raw.copy()
    bad.loc[bad.index[:10], "precpt"] = np.nan
    res = preprocess(bad)
    assert res.quality["imputed_values"]["precpt"] == 10
    assert res.daily["precpt"].notna().all()


def test_hours_matrix_handles_bad_rows():
    s = pd.Series([[1.0] * 24, None, [1.0] * 5])
    m = hours_matrix(s)
    assert not np.isnan(m[0]).any() and np.isnan(m[1]).all() and np.isnan(m[2]).all()


def test_encoding_detection_flags_wrong_semantics():
    stock = np.zeros((50, 24))
    stock[:, 10:14] = 1  # four "1" hours inside 6-22
    ok = detect_stockout_encoding(np.full(50, 4.0), stock)
    assert ok["verified"] and ok["best"]["out_of_stock_value"] == 1
    bad = detect_stockout_encoding(np.full(50, 9.0), stock)
    assert not bad["verified"]


def test_required_columns_present_in_synthetic(raw):
    assert set(REQUIRED_COLUMNS) <= set(raw.columns)
