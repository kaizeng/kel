"""Regime-conditional ETF allocation strategies.

Allocation philosophy
---------------------
- 3 regimes: **bear**, **neutral**, **bull** (matching the default HMM).
- Bear regime diversifies across short-duration bonds, gold, managed
  futures, and commodities — avoiding the "TLT trap" where duration
  adds to drawdown in rate-driven selloffs.
- Neutral carries a balanced 60/40 tilt with credit and real assets.
- Bull goes risk-on with overweight equity + growth.

Legacy 6-regime allocations are retained as ``LEGACY_REGIME_ALLOCATIONS``
for backward compatibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── 3-Regime allocations (recommended default) ──────────────────

DEFAULT_REGIME_ALLOCATIONS: dict[str, dict[str, float]] = {
    "bear": {
        # Defensive: short-duration, gold, managed futures, commodities
        # Avoids heavy TLT — bonds can sell off alongside equities
        "SHY": 0.25,
        "IEF": 0.10,
        "TLT": 0.05,   # minimal duration
        "GLD": 0.20,
        "DBMF": 0.15,  # managed futures for true non-correlation
        "DBC": 0.10,   # commodities hedge
        "BTAL": 0.10,
        "TIP": 0.05,
    },
    "neutral": {
        # Balanced: diversified 60/40-ish with credit + real assets
        "SPY": 0.20,
        "VIG": 0.10,
        "EFA": 0.05,
        "AGG": 0.15,
        "IEF": 0.10,
        "TIP": 0.10,
        "LQD": 0.05,
        "GLD": 0.10,
        "VNQ": 0.05,
        "DBC": 0.05,
        "DBMF": 0.05,
    },
    "bull": {
        # Risk-on: overweight equity, growth + EM + HYG
        "SPY": 0.30,
        "QQQ": 0.15,
        "IWM": 0.05,
        "EFA": 0.10,
        "EEM": 0.10,
        "VNQ": 0.10,
        "HYG": 0.05,
        "GLD": 0.05,
        "AGG": 0.05,
        "TIP": 0.05,
    },
}


# ── Legacy 6-regime allocations (for backward compatibility) ─────

LEGACY_REGIME_ALLOCATIONS: dict[str, dict[str, float]] = {
    "expansion": {
        "SPY": 0.30, "QQQ": 0.15, "EFA": 0.10, "EEM": 0.10,
        "AGG": 0.10, "VNQ": 0.10, "GLD": 0.05, "TIP": 0.05, "HYG": 0.05,
    },
    "goldilocks": {
        "SPY": 0.25, "QQQ": 0.15, "VUG": 0.10, "EFA": 0.10,
        "AGG": 0.15, "LQD": 0.10, "VNQ": 0.10, "GLD": 0.05,
    },
    "reflation": {
        "SPY": 0.15, "IWM": 0.10, "EEM": 0.10, "DBC": 0.10,
        "TIP": 0.15, "VNQ": 0.10, "GLD": 0.10, "SHY": 0.10, "HYG": 0.10,
    },
    "contraction": {
        "SHY": 0.20, "IEF": 0.15, "TLT": 0.20, "AGG": 0.15,
        "GLD": 0.15, "VIG": 0.10, "BTAL": 0.05,
    },
    "stagflation": {
        "GLD": 0.20, "TIP": 0.15, "DBC": 0.15, "SHY": 0.15,
        "VIG": 0.10, "BTAL": 0.10, "EEM": 0.05, "VNQ": 0.10,
    },
    "crisis": {
        "SHY": 0.30, "TLT": 0.25, "GLD": 0.20, "IEF": 0.15,
        "BTAL": 0.10,
    },
}


@dataclass
class RegimeAllocator:
    """Map regime labels to ETF portfolio allocations.

    Parameters
    ----------
    allocations : dict
        Mapping of regime_name → {ticker: weight}.
    transition_blend : int
        Number of days to blend between regimes during transitions.
    """

    allocations: dict[str, dict[str, float]] = field(
        default_factory=lambda: DEFAULT_REGIME_ALLOCATIONS
    )
    transition_blend: int = 5

    def get_weights(self, regime: str) -> pd.Series:
        """Return target weights for a given regime."""
        if regime not in self.allocations:
            logger.warning("Unknown regime '%s', defaulting to equal weight", regime)
            all_tickers = set()
            for alloc in self.allocations.values():
                all_tickers.update(alloc.keys())
            n = len(all_tickers)
            return pd.Series({t: 1 / n for t in all_tickers}, name="weight")

        weights = pd.Series(self.allocations[regime], name="weight")
        return weights / weights.sum()  # ensure normalized

    def generate_weight_series(self, regimes: pd.Series) -> pd.DataFrame:
        """Generate a time-series of portfolio weights from regime labels.

        Parameters
        ----------
        regimes : pd.Series
            DatetimeIndex → regime label.

        Returns
        -------
        pd.DataFrame
            DatetimeIndex × tickers weight matrix.
        """
        all_tickers = sorted(
            set(t for alloc in self.allocations.values() for t in alloc)
        )
        weights = pd.DataFrame(0.0, index=regimes.index, columns=all_tickers)

        for date, regime in regimes.items():
            if pd.isna(regime):
                continue
            w = self.get_weights(regime)
            for ticker, weight in w.items():
                if ticker in weights.columns:
                    weights.loc[date, ticker] = weight

        # Optional: smooth transitions
        if self.transition_blend > 1:
            weights = weights.rolling(self.transition_blend, min_periods=1).mean()

        return weights
