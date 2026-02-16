"""Data processing utilities – transforms, alignment, and feature engineering."""

from __future__ import annotations

import pandas as pd
import numpy as np


def resample_to_monthly(df: pd.DataFrame, method: str = "last") -> pd.DataFrame:
    """Resample a daily DataFrame to month-end frequency.

    Parameters
    ----------
    df : pd.DataFrame
        Daily-frequency data with DatetimeIndex.
    method : str
        Aggregation method: 'last', 'mean', 'first'.
    """
    resampler = df.resample("ME")
    if method == "last":
        return resampler.last()
    elif method == "mean":
        return resampler.mean()
    elif method == "first":
        return resampler.first()
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_rolling_returns(prices: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """Compute rolling total returns over multiple windows (in trading days)."""
    windows = windows or [21, 63, 126, 252]  # 1m, 3m, 6m, 12m
    frames = {}
    for w in windows:
        frames[f"ret_{w}d"] = prices.pct_change(w)
    return pd.concat(frames, axis=1)


def compute_rolling_volatility(
    returns: pd.DataFrame, window: int = 63, annualize: bool = True
) -> pd.DataFrame:
    """Annualised rolling volatility."""
    vol = returns.rolling(window).std()
    if annualize:
        vol *= np.sqrt(252)
    return vol


def zscore(series: pd.Series | pd.DataFrame, window: int = 252) -> pd.Series | pd.DataFrame:
    """Rolling z-score normalisation."""
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std


def align_datasets(*dfs: pd.DataFrame, how: str = "inner") -> list[pd.DataFrame]:
    """Align multiple DataFrames on their common date index."""
    common_idx = dfs[0].index
    for df in dfs[1:]:
        common_idx = common_idx.join(df.index, how=how)
    return [df.reindex(common_idx) for df in dfs]


def forward_fill_and_clip(df: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """Forward-fill missing values with a maximum gap limit."""
    return df.ffill(limit=max_gap)
