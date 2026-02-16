"""Regime-conditional ETF allocation strategies.

Allocation philosophy
---------------------
- 3 regimes: **bear**, **neutral**, **bull** (matching the default HMM).
- **V2** (default): Broad asset-class ETFs (SPY, TLT, GLD, AGG, …).
  Bear avoids the "TLT trap" via short-duration + gold + managed futures.
- **V3**: Sector & thematic ETF universe (SMH, XBI, XOP, CIBR, …).
  59 tickers spanning SPDR sectors, thematic, country, crypto, and
  commodity ETFs. Bear rotates into T-bills, gold miners, and
  defensive sectors; bull concentrates on semis, software, and EM.

Use ``RegimeAllocator(version="v3")`` or ``RegimeAdvisor(version="v3")``
to switch.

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


# ══════════════════════════════════════════════════════════════════
#  V2 — Broad asset-class allocations (original default)
# ══════════════════════════════════════════════════════════════════

V2_REGIME_ALLOCATIONS: dict[str, dict[str, float]] = {
    "bear": {
        # Defensive: short-duration, gold, managed futures, commodities
        "SHY": 0.25,
        "IEF": 0.10,
        "TLT": 0.05,
        "GLD": 0.20,
        "DBMF": 0.15,
        "DBC": 0.10,
        "BTAL": 0.10,
        "TIP": 0.05,
    },
    "neutral": {
        # Balanced 60/40-ish with credit + real assets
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
        # Risk-on: overweight equity, growth + EM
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

# Backward-compat alias
DEFAULT_REGIME_ALLOCATIONS = V2_REGIME_ALLOCATIONS


# ══════════════════════════════════════════════════════════════════
#  V3 — Sector & thematic ETF allocations
# ══════════════════════════════════════════════════════════════════

V3_ETF_UNIVERSE: list[str] = [
    # Sectors
    "XLK", "XLF", "XLV", "XLY", "XLP", "XLU", "XLE", "XLI", "XLB",
    "XLRE", "XLC",
    # Thematic / industry
    "SMH", "XBI", "XOP", "IGV", "GDX", "XRT", "XME", "XHB", "KRE",
    "KIE", "IYZ", "KCE", "CIBR", "IHI", "IAI", "AMLP", "ICLN", "GUNR",
    "ITA", "PHO", "JETS", "PAVE", "URA", "IYT", "UNG", "BITQ", "MSOS",
    # Broad / size
    "SPY", "QQQ", "IWM", "IJH", "EEM", "EFA",
    # Country
    "FXI", "EWJ", "ARGT", "EWZ", "KWEB",
    # Fixed income
    "TLT", "HYG", "MUB", "BKLN", "BIL", "TIP", "PFF",
    # Commodities
    "GLD", "SLV",
    # Volatility
    "VXX",
]

V3_REGIME_ALLOCATIONS: dict[str, dict[str, float]] = {
    "bear": {
        # Defensive: T-bills, gold, precious-metals miners,
        # utilities, staples, healthcare, munis, TIPS, defence
        "BIL":  0.15,   # T-bills (near-cash)
        "GLD":  0.12,   # Gold
        "XLP":  0.10,   # Consumer Staples
        "XLU":  0.10,   # Utilities
        "XLV":  0.08,   # Healthcare
        "MUB":  0.08,   # Municipal Bonds
        "TIP":  0.07,   # TIPS
        "GDX":  0.06,   # Gold Miners
        "SLV":  0.05,   # Silver
        "ITA":  0.05,   # Aerospace & Defence
        "PFF":  0.05,   # Preferred Stock
        "GUNR": 0.05,   # Global Natural Resources
        "PHO":  0.04,   # Water Infrastructure
    },
    "neutral": {
        # Balanced: broad equity core + defensive sectors + bonds
        "SPY":  0.12,   # S&P 500 core
        "QQQ":  0.08,   # Nasdaq 100
        "XLV":  0.07,   # Healthcare
        "XLF":  0.05,   # Financials
        "XLI":  0.05,   # Industrials
        "IJH":  0.05,   # Mid-Cap
        "EFA":  0.05,   # Developed Intl
        "TLT":  0.05,   # Long Treasuries
        "GLD":  0.05,   # Gold
        "TIP":  0.05,   # TIPS
        "PAVE": 0.05,   # Infrastructure
        "CIBR": 0.04,   # Cybersecurity
        "XLP":  0.04,   # Staples
        "MUB":  0.04,   # Munis
        "IGV":  0.04,   # Software
        "IHI":  0.04,   # Medical Devices
        "ITA":  0.04,   # Defence
        "PFF":  0.04,   # Preferred Stock
    },
    "bull": {
        # Risk-on: semis, software, biotech, EM, small-cap,
        # thematic/cyclical bets
        "SMH":  0.10,   # Semiconductors
        "QQQ":  0.10,   # Nasdaq 100
        "SPY":  0.08,   # S&P 500
        "IGV":  0.06,   # Software
        "XBI":  0.05,   # Biotech
        "IWM":  0.05,   # Small Cap
        "EEM":  0.05,   # Emerging Markets
        "KWEB": 0.05,   # China Tech
        "KRE":  0.04,   # Regional Banks
        "XOP":  0.04,   # Oil & Gas E&P
        "CIBR": 0.04,   # Cybersecurity
        "PAVE": 0.04,   # Infrastructure
        "XHB":  0.04,   # Homebuilders
        "XLE":  0.04,   # Energy
        "EWZ":  0.04,   # Brazil
        "FXI":  0.03,   # China
        "XME":  0.03,   # Metals & Mining
        "HYG":  0.04,   # High Yield
        "ARGT": 0.04,   # Argentina
        "BITQ": 0.04,   # Crypto Equities
    },
}


# ══════════════════════════════════════════════════════════════════
#  Version registry
# ══════════════════════════════════════════════════════════════════

STRATEGY_VERSIONS: dict[str, dict[str, dict[str, float]]] = {
    "v2": V2_REGIME_ALLOCATIONS,
    "v3": V3_REGIME_ALLOCATIONS,
}


def get_allocations(version: str = "v2") -> dict[str, dict[str, float]]:
    """Return the regime-allocation dict for a given strategy version.

    Parameters
    ----------
    version : str
        ``"v2"`` (broad asset-class) or ``"v3"`` (sector/thematic).

    Returns
    -------
    dict[str, dict[str, float]]
    """
    key = version.lower().strip()
    if key not in STRATEGY_VERSIONS:
        raise ValueError(
            f"Unknown strategy version '{version}'. "
            f"Available: {sorted(STRATEGY_VERSIONS)}"
        )
    return STRATEGY_VERSIONS[key]


def get_etf_universe(version: str = "v2") -> list[str]:
    """Return the full ETF ticker list needed for a strategy version.

    Includes all tickers from allocations plus feature-builder
    dependencies (SPY, TLT, HYG, IEF).
    """
    allocs = get_allocations(version)
    tickers = set()
    for regime_weights in allocs.values():
        tickers.update(regime_weights.keys())
    # Ensure feature-builder dependencies are present
    tickers.update(["SPY", "TLT", "HYG"])
    return sorted(tickers)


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
    version : str or None
        Strategy version (``"v2"`` or ``"v3"``).  When provided, the
        matching allocation dict is loaded automatically and *allocations*
        is ignored.
    allocations : dict
        Mapping of regime_name → {ticker: weight}.
        Used only when *version* is ``None``.
    transition_blend : int
        Number of days to blend between regimes during transitions.
    """

    version: str | None = None
    allocations: dict[str, dict[str, float]] = field(
        default_factory=lambda: V2_REGIME_ALLOCATIONS
    )
    transition_blend: int = 5

    def __post_init__(self) -> None:
        if self.version is not None:
            self.allocations = get_allocations(self.version)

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
