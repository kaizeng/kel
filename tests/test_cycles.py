"""Tests for cycle analysis."""

import numpy as np
import pandas as pd
import pytest

from kel.cycles.dating import CycleDating, YieldCurveAnalyzer
from kel.cycles.indicators import compute_diffusion_index, composite_leading_index


@pytest.fixture
def cyclical_series():
    """Monthly series with clear cycles."""
    dates = pd.date_range("2000-01-01", "2020-12-31", freq="ME")
    values = 100 + 10 * np.sin(np.linspace(0, 6 * np.pi, len(dates)))
    # Add a little noise
    np.random.seed(42)
    values += np.random.normal(0, 0.5, len(dates))
    return pd.Series(values, index=dates, name="indicator")


class TestCycleDating:
    def test_find_turning_points(self, cyclical_series):
        dater = CycleDating(min_phase_months=6, extrema_order=6)
        tp = dater.find_turning_points(cyclical_series)
        assert len(tp) > 0
        assert set(tp["type"].unique()) == {"peak", "trough"}

    def test_classify_phases(self, cyclical_series):
        dater = CycleDating(min_phase_months=6)
        phases = dater.classify_phases(cyclical_series)
        valid = {"expansion", "contraction"}
        assert set(phases.dropna().unique()).issubset(valid)


class TestYieldCurveAnalyzer:
    @pytest.fixture
    def spread_data(self):
        dates = pd.date_range("2000-01-01", "2023-12-31", freq="B")
        np.random.seed(42)
        spread = pd.Series(
            np.cumsum(np.random.normal(0, 0.01, len(dates))) + 1.0,
            index=dates,
            name="T10Y2Y",
        )
        return spread

    def test_classify_curve(self, spread_data):
        yc = YieldCurveAnalyzer()
        regimes = yc.classify_curve(spread_data)
        valid = {"inverted", "flat", "normal", "steep"}
        assert set(regimes.dropna().unique()).issubset(valid)

    def test_recession_probability_range(self, spread_data):
        yc = YieldCurveAnalyzer()
        prob = yc.recession_probability(spread_data)
        assert prob.min() >= 0
        assert prob.max() <= 1


class TestIndicators:
    @pytest.fixture
    def indicator_panel(self):
        dates = pd.date_range("2000-01-01", "2020-12-31", freq="ME")
        np.random.seed(42)
        return pd.DataFrame(
            {
                "ind1": np.random.randn(len(dates)).cumsum(),
                "ind2": np.random.randn(len(dates)).cumsum(),
                "ind3": np.random.randn(len(dates)).cumsum(),
            },
            index=dates,
        )

    def test_diffusion_index(self, indicator_panel):
        di = compute_diffusion_index(indicator_panel, window=6)
        assert len(di) == len(indicator_panel)
        assert di.dropna().min() >= 0
        assert di.dropna().max() <= 1

    def test_composite_leading(self, indicator_panel):
        cli = composite_leading_index(indicator_panel, zscore_window=60)
        assert len(cli) == len(indicator_panel)
