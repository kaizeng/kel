"""Performance analytics and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def performance_summary(result) -> pd.DataFrame:
    """Format backtest metrics as a readable DataFrame."""
    m = result.metrics
    fmt = {
        "Total Return": f"{m.get('total_return', 0):.1%}",
        "CAGR": f"{m.get('cagr', 0):.2%}",
        "Annualised Vol": f"{m.get('annualized_vol', 0):.2%}",
        "Sharpe Ratio": f"{m.get('sharpe_ratio', 0):.2f}",
        "Max Drawdown": f"{m.get('max_drawdown', 0):.1%}",
        "Calmar Ratio": f"{m.get('calmar_ratio', 0):.2f}",
    }
    if "benchmark_cagr" in m:
        fmt["Benchmark CAGR"] = f"{m['benchmark_cagr']:.2%}"
        fmt["Excess CAGR"] = f"{m['excess_cagr']:.2%}"
        fmt["Information Ratio"] = f"{m.get('information_ratio', 0):.2f}"

    return pd.DataFrame.from_dict(fmt, orient="index", columns=["Value"])


def plot_backtest(result, regimes: pd.Series | None = None, figsize=(16, 12)):
    """Generate a multi-panel backtest report chart.

    Panels: equity curve, drawdown, weights over time, (optional) regime overlay.
    """
    n_panels = 4 if regimes is not None else 3
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(n_panels, 1, height_ratios=[3, 1, 2] + ([1] if regimes is not None else []))

    # 1. Equity curve
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(result.portfolio_value, label="Strategy", linewidth=1.5)
    if result.benchmark_value is not None:
        ax1.plot(result.benchmark_value, label="Benchmark", linewidth=1, alpha=0.7)
    ax1.set_title("Equity Curve")
    ax1.legend()
    ax1.set_ylabel("Portfolio Value")

    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    peak = result.portfolio_value.cummax()
    dd = (result.portfolio_value - peak) / peak
    ax2.fill_between(dd.index, dd.values, 0, alpha=0.5, color="red")
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown")

    # 3. Weights
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    # Show top holdings only for readability
    avg_weight = result.weights_history.mean().sort_values(ascending=False)
    top_n = min(8, len(avg_weight))
    top_tickers = avg_weight.head(top_n).index.tolist()
    weights_plot = result.weights_history[top_tickers]
    ax3.stackplot(weights_plot.index, weights_plot.T, labels=top_tickers, alpha=0.8)
    ax3.set_title(f"Portfolio Weights (top {top_n})")
    ax3.legend(loc="upper left", ncol=4, fontsize=8)
    ax3.set_ylim(0, 1)

    # 4. Regime overlay
    if regimes is not None and n_panels == 4:
        from kel.regimes.visualization import REGIME_COLORS

        ax4 = fig.add_subplot(gs[3], sharex=ax1)
        for regime in regimes.dropna().unique():
            mask = regimes == regime
            color = REGIME_COLORS.get(regime, "#cccccc")
            ax4.fill_between(regimes.index, 0, 1, where=mask, alpha=0.5, color=color, label=regime)
        ax4.set_title("Regimes")
        ax4.legend(loc="upper left", ncol=4, fontsize=8)
        ax4.set_yticks([])

    plt.tight_layout()
    return fig


def monthly_returns_heatmap(returns: pd.Series, figsize=(12, 8)):
    """Plot a calendar heatmap of monthly returns."""
    import seaborn as sns

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    pivot = pd.pivot_table(
        pd.DataFrame({"return": monthly, "year": monthly.index.year, "month": monthly.index.month}),
        values="return",
        index="year",
        columns="month",
    )
    pivot.columns = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot, annot=True, fmt=".1%", center=0, cmap="RdYlGn",
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Monthly Returns Heatmap")
    plt.tight_layout()
    return fig
