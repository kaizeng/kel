"""Rule-based regime classification using macro indicators.

Classic 2×2 framework:
    - Growth↑ & Inflation↓ → Goldilocks
    - Growth↑ & Inflation↑ → Reflation
    - Growth↓ & Inflation↑ → Stagflation
    - Growth↓ & Inflation↓ → Deflation / Contraction
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kel.config import get_config

logger = logging.getLogger(__name__)

REGIME_NAMES = {
    (True, False): "goldilocks",
    (True, True): "reflation",
    (False, True): "stagflation",
    (False, False): "contraction",
}


@dataclass
class RuleBasedRegimeClassifier:
    """Classify regimes using growth momentum × inflation momentum.

    Parameters
    ----------
    growth_series : str
        Column name for growth indicator (or z-score).
    inflation_series : str
        Column name for inflation indicator (or z-score).
    growth_threshold : float
        Above this = "rising growth".
    inflation_threshold : float
        Above this = "rising inflation".
    use_momentum : bool
        If True, classify based on rate-of-change rather than level.
    momentum_window : int
        Rolling window for computing momentum (months).
    """

    growth_series: str = "growth_zscore"
    inflation_series: str = "inflation_zscore"
    growth_threshold: float = 0.0
    inflation_threshold: float = 0.0
    use_momentum: bool = True
    momentum_window: int = 12

    def classify(self, data: pd.DataFrame) -> pd.Series:
        """Assign a regime label to each row.

        Parameters
        ----------
        data : pd.DataFrame
            Must contain columns matching growth_series and inflation_series.

        Returns
        -------
        pd.Series
            Regime labels indexed by date.
        """
        growth = data[self.growth_series].copy()
        inflation = data[self.inflation_series].copy()

        if self.use_momentum:
            growth = growth.diff(self.momentum_window)
            inflation = inflation.diff(self.momentum_window)

        growth_up = growth > self.growth_threshold
        inflation_up = inflation > self.inflation_threshold

        regime = pd.Series(index=data.index, dtype="object", name="regime")
        for (g, i), label in REGIME_NAMES.items():
            mask = (growth_up == g) & (inflation_up == i)
            regime[mask] = label

        return regime

    def classify_with_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return regime labels plus underlying growth/inflation scores."""
        regimes = self.classify(data)
        growth = data[self.growth_series]
        inflation = data[self.inflation_series]
        return pd.DataFrame(
            {
                "regime": regimes,
                "growth_score": growth,
                "inflation_score": inflation,
            }
        )


def build_composite_indicator(
    growth_indicators: pd.DataFrame,
    inflation_indicators: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """Build composite growth & inflation z-scores from multiple series.

    Takes the average z-score across available indicators.

    Returns
    -------
    pd.DataFrame
        Columns: growth_zscore, inflation_zscore
    """
    from kel.data.processing import zscore

    growth_z = growth_indicators.apply(lambda s: zscore(s, window=window)).mean(axis=1)
    inflation_z = inflation_indicators.apply(lambda s: zscore(s, window=window)).mean(axis=1)

    return pd.DataFrame(
        {
            "growth_zscore": growth_z,
            "inflation_zscore": inflation_z,
        }
    )
