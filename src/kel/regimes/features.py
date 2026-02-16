"""Feature engineering for regime detection.

Addresses the "Low-Volatility Trap" by combining price-based features with
macro / cross-asset signals that help distinguish between panic-driven
volatility and healthy volatile expansions.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_regime_features(
    prices: pd.DataFrame,
    ticker: str = "SPY",
    *,
    macro: pd.DataFrame | None = None,
    window_short: int = 21,
    window_long: int = 63,
    zscore_lookback: int = 252,
) -> pd.DataFrame:
    """Build an enriched feature matrix for HMM regime detection.

    Base features (always available – price data only):
        - return_21d:  21-day rolling mean return
        - vol_21d:     21-day annualised volatility
        - vol_trend:   vol_21d / vol_63d – rising vs. falling volatility
        - momentum:    63-day price momentum (cum return)
        - ret_vol_ratio: return / volatility (mini Sharpe)

    Cross-asset features (when extra tickers present):
        - equity_bond_corr:  rolling corr(SPY, TLT) – detects correlation
          regime shifts (positive in rate-driven selloffs)
        - credit_spread:     HYG-IEF return differential as a proxy for
          high-yield OAS

    Macro features (when *macro* DataFrame supplied):
        - yield_spread:  T10Y2Y (10Y-2Y spread)
        - vix_proxy:     annualised vol rank (percentile over zscore_lookback)

    All features are z-scored over *zscore_lookback* to keep units
    comparable and avoid the raw-volatility domination that biases
    HMMs toward permanent crisis.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily adjusted-close prices, must contain *ticker* column.
    ticker : str
        Primary equity ticker for return / vol features.
    macro : pd.DataFrame, optional
        FRED macro data with a ``T10Y2Y`` column (and others).
    window_short, window_long : int
        Rolling windows (trading days) for short and long features.
    zscore_lookback : int
        Lookback period for z-score normalisation.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by date.
    """
    ret = prices[ticker].pct_change()

    feats: dict[str, pd.Series] = {}

    # ── Base features ────────────────────────────────────────────
    feats["return_short"] = ret.rolling(window_short).mean()
    vol_short = ret.rolling(window_short).std() * np.sqrt(252)
    vol_long = ret.rolling(window_long).std() * np.sqrt(252)
    feats["vol_short"] = vol_short
    feats["vol_trend"] = vol_short / vol_long  # >1 ⇒ vol rising
    feats["momentum"] = prices[ticker].pct_change(window_long)
    feats["ret_vol_ratio"] = feats["return_short"] / vol_short.replace(0, np.nan)

    # ── Cross-asset features ─────────────────────────────────────
    if "TLT" in prices.columns:
        ret_tlt = prices["TLT"].pct_change()
        feats["equity_bond_corr"] = ret.rolling(window_long).corr(ret_tlt)
    if {"HYG", "IEF"}.issubset(prices.columns):
        feats["credit_spread"] = (
            prices["HYG"].pct_change().rolling(window_short).mean()
            - prices["IEF"].pct_change().rolling(window_short).mean()
        )

    # ── Macro features ───────────────────────────────────────────
    if macro is not None and "T10Y2Y" in macro.columns:
        spread = macro["T10Y2Y"].reindex(prices.index, method="ffill")
        feats["yield_spread"] = spread

    # ── Assemble & z-score ───────────────────────────────────────
    df = pd.DataFrame(feats)
    df = _rolling_zscore(df, window=zscore_lookback)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    logger.info("Built regime features: %d obs × %d features", *df.shape)
    return df


def _rolling_zscore(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Apply rolling z-score to each column."""
    mean = df.rolling(window, min_periods=window // 2).mean()
    std = df.rolling(window, min_periods=window // 2).std()
    std = std.replace(0, np.nan)
    return (df - mean) / std
