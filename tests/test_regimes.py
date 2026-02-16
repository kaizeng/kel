"""Tests for regime detection."""

import numpy as np
import pandas as pd
import pytest

from kel.regimes.hmm import HMMRegimeDetector
from kel.regimes.rules import RuleBasedRegimeClassifier, REGIME_NAMES


@pytest.fixture
def synthetic_features():
    """Create synthetic multi-regime data."""
    np.random.seed(42)
    n = 500

    # Regime 1: low return, low vol
    r1 = np.random.normal(0.0001, 0.005, n)
    # Regime 2: high return, low vol
    r2 = np.random.normal(0.001, 0.005, n)
    # Regime 3: negative return, high vol
    r3 = np.random.normal(-0.001, 0.02, n)

    returns = np.concatenate([r1, r2, r3, r2, r1])
    vol = pd.Series(returns).rolling(21).std().values

    dates = pd.bdate_range("2015-01-01", periods=len(returns))
    return pd.DataFrame(
        {"return": returns, "volatility": vol},
        index=dates,
    ).dropna()


class TestHMMRegimeDetector:
    def test_fit_predict(self, synthetic_features):
        detector = HMMRegimeDetector(n_regimes=3)
        detector.fit(synthetic_features)
        regimes = detector.predict(synthetic_features)

        assert len(regimes) == len(synthetic_features)
        assert set(regimes.unique()).issubset({0, 1, 2})

    def test_predict_proba(self, synthetic_features):
        detector = HMMRegimeDetector(n_regimes=3)
        detector.fit(synthetic_features)
        probs = detector.predict_proba(synthetic_features)

        assert probs.shape[1] == 3
        # Probabilities should sum to ~1
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_regime_labels(self, synthetic_features):
        detector = HMMRegimeDetector(n_regimes=3)
        detector.fit(synthetic_features)
        assert len(detector.regime_labels_) == 3


class TestRuleBasedClassifier:
    @pytest.fixture
    def macro_data(self):
        dates = pd.date_range("2010-01-01", "2020-12-31", freq="ME")
        np.random.seed(42)
        return pd.DataFrame(
            {
                "growth_zscore": np.sin(np.linspace(0, 4 * np.pi, len(dates))),
                "inflation_zscore": np.cos(np.linspace(0, 4 * np.pi, len(dates))),
            },
            index=dates,
        )

    def test_classify(self, macro_data):
        classifier = RuleBasedRegimeClassifier(use_momentum=False)
        regimes = classifier.classify(macro_data)
        assert len(regimes) == len(macro_data)
        valid_regimes = set(REGIME_NAMES.values())
        assert set(regimes.dropna().unique()).issubset(valid_regimes)

    def test_all_quadrants_present(self, macro_data):
        classifier = RuleBasedRegimeClassifier(use_momentum=False)
        regimes = classifier.classify(macro_data)
        # With sinusoidal data, all 4 quadrants should appear
        assert len(regimes.dropna().unique()) == 4
