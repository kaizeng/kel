"""Regime visualization helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes

REGIME_COLORS = {
    # 3-state labels
    "bear": "#e74c3c",
    "neutral": "#f39c12",
    "bull": "#2ecc71",
    # Legacy / 4+ state labels
    "expansion": "#2ecc71",
    "goldilocks": "#2ecc71",
    "recovery": "#3498db",
    "reflation": "#f39c12",
    "contraction": "#e74c3c",
    "stagflation": "#9b59b6",
    "crisis": "#c0392b",
}


def plot_regime_overlay(
    prices: pd.Series,
    regimes: pd.Series,
    title: str = "Price with Regime Overlay",
    ax: Axes | None = None,
    figsize: tuple[int, int] = (14, 6),
) -> Axes:
    """Plot price series with coloured background for each regime."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.plot(prices.index, prices.values, color="black", linewidth=0.8)

    unique_regimes = regimes.dropna().unique()
    for regime in unique_regimes:
        mask = regimes == regime
        color = REGIME_COLORS.get(regime, "#cccccc")
        ax.fill_between(
            regimes.index,
            prices.min() * 0.95,
            prices.max() * 1.05,
            where=mask,
            alpha=0.25,
            color=color,
            label=regime,
        )

    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    return ax


def plot_regime_distribution(
    regimes: pd.Series,
    ax: Axes | None = None,
    figsize: tuple[int, int] = (8, 5),
) -> Axes:
    """Bar chart showing time spent in each regime."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    counts = regimes.value_counts()
    colors = [REGIME_COLORS.get(r, "#cccccc") for r in counts.index]
    counts.plot.bar(ax=ax, color=colors)
    ax.set_ylabel("Observations")
    ax.set_title("Time Spent per Regime")
    plt.tight_layout()
    return ax


def plot_regime_returns(
    returns: pd.DataFrame,
    regimes: pd.Series,
    tickers: list[str] | None = None,
    figsize: tuple[int, int] = (12, 6),
) -> Axes:
    """Box plot of asset returns by regime."""
    if tickers:
        returns = returns[tickers]

    aligned_returns = returns.loc[regimes.dropna().index].copy()
    aligned_returns["regime"] = regimes

    melted = aligned_returns.melt(id_vars="regime", var_name="ticker", value_name="return")

    _, ax = plt.subplots(figsize=figsize)
    import seaborn as sns

    sns.boxplot(data=melted, x="ticker", y="return", hue="regime", ax=ax, palette=REGIME_COLORS)
    ax.set_title("Return Distribution by Regime")
    plt.tight_layout()
    return ax
