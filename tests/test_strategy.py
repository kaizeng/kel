"""Tests for strategy and backtest."""

import numpy as np
import pandas as pd
import pytest

from kel.strategy.allocation import RegimeAllocator
from kel.strategy.backtest import Backtester


@pytest.fixture
def sample_data():
    """Generate sample returns and regime data."""
    dates = pd.bdate_range("2015-01-01", "2023-12-31")
    np.random.seed(42)
    tickers = ["SPY", "TLT", "GLD", "AGG", "SHY", "IEF"]
    returns = pd.DataFrame(
        np.random.normal(0.0003, 0.01, (len(dates), len(tickers))),
        index=dates,
        columns=tickers,
    )

    # Synthetic regime sequence
    regime_cycle = ["expansion"] * 250 + ["contraction"] * 150 + ["recovery"] * 200 + ["crisis"] * 100
    regime_values = (regime_cycle * 10)[: len(dates)]
    regimes = pd.Series(regime_values, index=dates, name="regime")

    return returns, regimes


class TestRegimeAllocator:
    def test_get_weights(self):
        allocator = RegimeAllocator()
        weights = allocator.get_weights("expansion")
        assert abs(weights.sum() - 1.0) < 0.01

    def test_weight_series(self, sample_data):
        _, regimes = sample_data
        allocator = RegimeAllocator()
        weight_series = allocator.generate_weight_series(regimes)
        assert len(weight_series) == len(regimes)


class TestBacktester:
    def test_run(self, sample_data):
        returns, regimes = sample_data
        allocator = RegimeAllocator()
        weights = allocator.generate_weight_series(regimes)

        bt = Backtester(rebalance_frequency="monthly", transaction_cost_bps=10)
        result = bt.run(returns, weights, benchmark_returns=returns["SPY"])

        assert len(result.portfolio_returns) > 0
        assert result.portfolio_value.iloc[-1] > 0
        assert "cagr" in result.metrics
        assert "sharpe_ratio" in result.metrics
        assert "max_drawdown" in result.metrics

    def test_metrics_reasonable(self, sample_data):
        returns, regimes = sample_data
        allocator = RegimeAllocator()
        weights = allocator.generate_weight_series(regimes)

        bt = Backtester()
        result = bt.run(returns, weights)

        # Drawdown should be negative
        assert result.metrics["max_drawdown"] <= 0
        # Vol should be positive
        assert result.metrics["annualized_vol"] > 0
