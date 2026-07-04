"""
test_features.py

Basic unit tests for the feature engineering and diagnostic functions.
Run with:
    pytest test_features.py -v
"""

import numpy as np
import pandas as pd
import pytest

from features import add_lag_features, run_adf_test


@pytest.fixture
def sample_price_df():
    """A small, deterministic price series for testing."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    prices = [100, 101, 103, 102, 104, 106, 105, 107, 108, 110]
    return pd.DataFrame({"close": prices}, index=dates)


def test_add_lag_features_creates_expected_columns(sample_price_df):
    result = add_lag_features(sample_price_df, column="close", lags=(1, 2))
    assert "close_lag1" in result.columns
    assert "close_lag2" in result.columns


def test_add_lag_features_drops_nan_rows(sample_price_df):
    result = add_lag_features(sample_price_df, column="close", lags=(1, 2, 3))
    # First 3 rows should be dropped since lag-3 needs 3 prior values
    assert len(result) == len(sample_price_df) - 3
    assert result.isna().sum().sum() == 0


def test_add_lag_features_lag_values_are_correct(sample_price_df):
    result = add_lag_features(sample_price_df, column="close", lags=(1,))
    # The lag-1 value on any given row should equal the previous row's close
    original_closes = sample_price_df["close"].values
    for i, idx in enumerate(result.index):
        original_position = sample_price_df.index.get_loc(idx)
        expected_lag1 = original_closes[original_position - 1]
        assert result.loc[idx, "close_lag1"] == expected_lag1


def test_run_adf_test_returns_expected_keys(sample_price_df):
    result = run_adf_test(sample_price_df["close"], name="test_series")
    assert set(result.keys()) == {"name", "adf_statistic", "p_value", "is_stationary"}
    assert isinstance(result["is_stationary"], bool)


def test_run_adf_test_detects_trend_as_non_stationary(sample_price_df):
    # A steadily increasing series (like our fixture) should NOT be flagged
    # stationary at the 5% level — this is the whole point of the ADF test.
    result = run_adf_test(sample_price_df["close"], name="trending_series")
    assert result["is_stationary"] is False
