"""Regime detection sub-package.

Implements multiple approaches to identify economic regimes:
- Hidden Markov Models (HMM)
- Rule-based classification (growth × inflation quadrants)
- Composite regime scoring
"""

from kel.regimes.features import build_regime_features
from kel.regimes.hmm import HMMRegimeDetector
from kel.regimes.rules import RuleBasedRegimeClassifier

__all__ = ["build_regime_features", "HMMRegimeDetector", "RuleBasedRegimeClassifier"]
