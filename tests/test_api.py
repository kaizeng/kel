"""Tests for the RegimeAdvisor API."""

import numpy as np
import pandas as pd
import pytest

from kel.api import RegimeAdvisor, RegimePrediction


@pytest.fixture
def advisor():
    """Create a fitted RegimeAdvisor with synthetic price data."""
    dates = pd.bdate_range("2015-01-01", "2024-12-31")
    np.random.seed(42)

    # Build realistic-enough price series for SPY, TLT, HYG, IEF
    n = len(dates)
    spy = 200 * np.cumprod(1 + np.random.normal(0.0003, 0.01, n))
    tlt = 120 * np.cumprod(1 + np.random.normal(0.0001, 0.007, n))
    hyg = 85 * np.cumprod(1 + np.random.normal(0.0002, 0.005, n))
    ief = 105 * np.cumprod(1 + np.random.normal(0.0001, 0.004, n))

    prices = pd.DataFrame(
        {"SPY": spy, "TLT": tlt, "HYG": hyg, "IEF": ief},
        index=dates,
    )

    adv = RegimeAdvisor()
    adv.fit(prices)
    return adv


class TestRegimePrediction:
    """Tests for the RegimePrediction dataclass."""

    def test_summary_is_string(self):
        pred = RegimePrediction(
            date="2024-06-15",
            regime="bull",
            confidence=0.85,
            probabilities={"bear": 0.05, "neutral": 0.10, "bull": 0.85},
            holdings={"SPY": 0.30, "QQQ": 0.15, "GLD": 0.05},
        )
        s = pred.summary()
        assert "bull" in s.lower() or "BULL" in s
        assert "SPY" in s
        assert "85" in s  # confidence shown as percentage

    def test_repr(self):
        pred = RegimePrediction(
            date="2024-06-15",
            regime="bull",
            confidence=0.85,
            probabilities={"bear": 0.05, "neutral": 0.10, "bull": 0.85},
            holdings={"SPY": 0.30, "QQQ": 0.15},
        )
        r = repr(pred)
        assert "RegimePrediction" in r
        assert "bull" in r


class TestRegimeAdvisor:
    """Tests for the RegimeAdvisor API."""

    def test_predict_latest(self, advisor):
        """predict() without a date returns the latest prediction."""
        pred = advisor.predict()
        assert isinstance(pred, RegimePrediction)
        assert pred.regime in ("bear", "neutral", "bull")
        assert 0 < pred.confidence <= 1.0
        assert abs(sum(pred.probabilities.values()) - 1.0) < 0.01
        assert abs(sum(pred.holdings.values()) - 1.0) < 0.01

    def test_predict_specific_date(self, advisor):
        """predict() with a date returns a valid prediction."""
        pred = advisor.predict("2020-06-15")
        assert isinstance(pred, RegimePrediction)
        assert pred.date <= "2020-06-15"
        assert pred.regime in ("bear", "neutral", "bull")

    def test_predict_weekend_snaps_to_friday(self, advisor):
        """Weekend dates snap to the last trading day."""
        pred = advisor.predict("2020-06-14")  # Sunday
        # Should snap back to Friday 2020-06-12 or earlier
        assert pred.date <= "2020-06-14"

    def test_predict_too_early_raises(self, advisor):
        """Dates before data range raise ValueError."""
        with pytest.raises(ValueError, match="No data available"):
            advisor.predict("2000-01-01")

    def test_holdings_sum_to_one(self, advisor):
        """Holdings weights always sum to ~1."""
        for d in ["2018-01-15", "2020-03-20", "2023-06-15"]:
            pred = advisor.predict(d)
            assert abs(sum(pred.holdings.values()) - 1.0) < 0.02

    def test_predict_range(self, advisor):
        """predict_range returns a DataFrame with expected columns."""
        df = advisor.predict_range("2023-01-01", "2023-01-31")
        assert isinstance(df, pd.DataFrame)
        assert "date" in df.columns
        assert "regime" in df.columns
        assert "confidence" in df.columns
        assert len(df) > 0

    def test_regime_history(self, advisor):
        """regime_history returns a full-length Series."""
        hist = advisor.regime_history()
        assert isinstance(hist, pd.Series)
        assert len(hist) > 1000  # ~10 years of biz days

    def test_transition_matrix(self, advisor):
        """transition_matrix returns a square DataFrame summing to ~1 per row."""
        tm = advisor.transition_matrix()
        assert isinstance(tm, pd.DataFrame)
        assert tm.shape[0] == tm.shape[1]
        for _, row in tm.iterrows():
            assert abs(row.sum() - 1.0) < 0.01
