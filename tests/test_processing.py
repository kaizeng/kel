"""Tests for data processing utilities."""

import numpy as np
import pandas as pd
import pytest

from kel.data.processing import (
    align_datasets,
    compute_rolling_returns,
    compute_rolling_volatility,
    resample_to_monthly,
    zscore,
)


@pytest.fixture
def sample_daily_prices():
    """Create sample daily price data."""
    dates = pd.bdate_range("2020-01-01", "2022-12-31")
    np.random.seed(42)
    data = {
        "SPY": 100 * np.cumprod(1 + np.random.normal(0.0003, 0.01, len(dates))),
        "TLT": 100 * np.cumprod(1 + np.random.normal(0.0001, 0.008, len(dates))),
        "GLD": 100 * np.cumprod(1 + np.random.normal(0.0002, 0.009, len(dates))),
    }
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_returns(sample_daily_prices):
    return sample_daily_prices.pct_change().dropna()


class TestResampleToMonthly:
    def test_output_frequency(self, sample_daily_prices):
        monthly = resample_to_monthly(sample_daily_prices)
        # Month-end frequency
        assert len(monthly) < len(sample_daily_prices)
        assert len(monthly) > 30  # roughly 36 months

    def test_methods(self, sample_daily_prices):
        last = resample_to_monthly(sample_daily_prices, method="last")
        mean = resample_to_monthly(sample_daily_prices, method="mean")
        assert not last.equals(mean)


class TestRollingReturns:
    def test_default_windows(self, sample_daily_prices):
        result = compute_rolling_returns(sample_daily_prices)
        assert isinstance(result.columns, pd.MultiIndex)
        assert "ret_21d" in result.columns.get_level_values(0)
        assert "ret_252d" in result.columns.get_level_values(0)


class TestRollingVolatility:
    def test_annualised(self, sample_returns):
        vol = compute_rolling_volatility(sample_returns, window=21, annualize=True)
        # Annualised vol should be in reasonable range (5%-50%)
        recent_vol = vol.iloc[-1]
        assert (recent_vol > 0).all()

    def test_not_annualised(self, sample_returns):
        vol = compute_rolling_volatility(sample_returns, window=21, annualize=False)
        vol_ann = compute_rolling_volatility(sample_returns, window=21, annualize=True)
        # Non-annualised should be smaller
        assert (vol.iloc[-1] < vol_ann.iloc[-1]).all()


class TestZscore:
    def test_output_shape(self, sample_returns):
        z = zscore(sample_returns["SPY"], window=63)
        assert len(z) == len(sample_returns)

    def test_recent_values_bounded(self, sample_returns):
        z = zscore(sample_returns["SPY"], window=252)
        recent = z.dropna().iloc[-100:]
        assert recent.abs().mean() < 5  # z-scores shouldn't be extreme


class TestAlignDatasets:
    def test_inner_join(self):
        idx1 = pd.date_range("2020-01-01", "2020-12-31")
        idx2 = pd.date_range("2020-06-01", "2021-06-30")
        df1 = pd.DataFrame({"a": range(len(idx1))}, index=idx1)
        df2 = pd.DataFrame({"b": range(len(idx2))}, index=idx2)
        aligned = align_datasets(df1, df2)
        assert len(aligned[0]) == len(aligned[1])
        assert aligned[0].index[0] >= pd.Timestamp("2020-06-01")
