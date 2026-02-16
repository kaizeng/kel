"""Performance analytics and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec


# ── Professional colour palette ──────────────────────────────────
_NAVY   = "#1a2a3a"
_BLUE   = "#2563eb"
_GREY   = "#94a3b8"
_RED    = "#dc2626"
_GREEN  = "#16a34a"
_GOLD   = "#d97706"
_BG     = "#f8fafc"
_GRID   = "#e2e8f0"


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


def _style_axis(ax, title: str = "", ylabel: str = "", show_xaxis: bool = False):
    """Apply consistent professional styling to an axis."""
    ax.set_facecolor(_BG)
    ax.grid(True, axis="y", color=_GRID, linewidth=0.6, alpha=0.8)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_GRID)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_NAVY, labelsize=8)
    if title:
        ax.set_title(title, fontsize=10, fontweight="600", color=_NAVY,
                      loc="left", pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=_NAVY)
    if not show_xaxis:
        ax.tick_params(axis="x", labelbottom=False)


def _compute_benchmark_stats(result) -> dict:
    """Compute benchmark-side stats for the KPI strip."""
    m = result.metrics
    stats = {}
    if result.benchmark_value is not None:
        b_peak = result.benchmark_value.cummax()
        b_dd = (result.benchmark_value - b_peak) / b_peak
        stats["bench_max_dd"] = b_dd.min()
        b_vol = result.benchmark_returns.std() * np.sqrt(252) if result.benchmark_returns is not None else 0
        stats["bench_vol"] = b_vol
        stats["bench_cagr"] = m.get("benchmark_cagr", 0)
        stats["bench_sharpe"] = stats["bench_cagr"] / b_vol if b_vol > 0 else 0
        stats["bench_calmar"] = stats["bench_cagr"] / abs(stats["bench_max_dd"]) if stats["bench_max_dd"] != 0 else 0
    return stats


def plot_backtest(
    result,
    regimes: pd.Series | None = None,
    figsize=(16, 14),
    title: str = "Strategy Performance Report",
):
    """Generate a professional multi-panel backtest report.

    Layout:
      Row 0: KPI stat strip (strategy vs benchmark)
      Row 1: Equity curve (log-scale, with regime background shading)
      Row 2: Drawdown profile
      Row 3: Allocation weights (stacked area)
      Row 4: Regime timeline (if regimes provided)

    Parameters
    ----------
    result : BacktestResult
    regimes : pd.Series, optional
    figsize : tuple
    title : str
    """
    has_regimes = regimes is not None
    n_panels = 5 if has_regimes else 4

    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.04)

    heights = [0.6, 3.5, 1.2, 2.0] + ([0.8] if has_regimes else [])
    gs = GridSpec(n_panels, 1, figure=fig, height_ratios=heights,
                  hspace=0.35)

    m = result.metrics
    bench = _compute_benchmark_stats(result)

    # ── Row 0: Title + KPI strip ─────────────────────────────────
    ax_kpi = fig.add_subplot(gs[0])
    ax_kpi.set_xlim(0, 1)
    ax_kpi.set_ylim(0, 1)
    ax_kpi.axis("off")

    # Title bar
    fig.text(0.06, 0.95, title, fontsize=16, fontweight="700",
             color=_NAVY, va="top", ha="left")
    start_date = result.portfolio_value.index[0].strftime("%b %Y")
    end_date = result.portfolio_value.index[-1].strftime("%b %Y")
    fig.text(0.06, 0.92, f"{start_date}  –  {end_date}",
             fontsize=9, color=_GREY, va="top")

    # KPI boxes
    kpis = [
        ("CAGR",       f"{m.get('cagr', 0):.1%}",
         f"{bench.get('bench_cagr', 0):.1%}" if bench else "–"),
        ("Sharpe",     f"{m.get('sharpe_ratio', 0):.2f}",
         f"{bench.get('bench_sharpe', 0):.2f}" if bench else "–"),
        ("Max DD",     f"{m.get('max_drawdown', 0):.1%}",
         f"{bench.get('bench_max_dd', 0):.1%}" if bench else "–"),
        ("Calmar",     f"{m.get('calmar_ratio', 0):.2f}",
         f"{bench.get('bench_calmar', 0):.2f}" if bench else "–"),
        ("Vol",        f"{m.get('annualized_vol', 0):.1%}",
         f"{bench.get('bench_vol', 0):.1%}" if bench else "–"),
        ("Excess",     f"{m.get('excess_cagr', 0):+.1%}" if "excess_cagr" in m else "–",
         ""),
        ("Info Ratio", f"{m.get('information_ratio', 0):.2f}" if "information_ratio" in m else "–",
         ""),
    ]

    n_kpis = len(kpis)
    box_w = 0.88 / n_kpis
    for i, (label, strat_val, bench_val) in enumerate(kpis):
        x = 0.06 + i * box_w
        # Label
        ax_kpi.text(x + box_w / 2, 0.85, label, fontsize=7.5,
                    color=_GREY, ha="center", va="top",
                    fontweight="600", transform=ax_kpi.transAxes)
        # Strategy value
        ax_kpi.text(x + box_w / 2, 0.48, strat_val, fontsize=13,
                    color=_BLUE, ha="center", va="center",
                    fontweight="700", transform=ax_kpi.transAxes)
        # Bench value under
        if bench_val:
            ax_kpi.text(x + box_w / 2, 0.12, bench_val, fontsize=9,
                        color=_GREY, ha="center", va="center",
                        transform=ax_kpi.transAxes)
        # Separator
        if i < n_kpis - 1:
            sep_x = (i + 1) / n_kpis
            ax_kpi.plot([sep_x, sep_x], [0.1, 0.9], color=_GRID,
                        linewidth=0.8, transform=ax_kpi.transAxes,
                        clip_on=False)

    # Legend labels for KPI row
    ax_kpi.text(0.955, 0.50, "Strategy", fontsize=7, color=_BLUE,
                ha="right", va="center", fontweight="600",
                transform=ax_kpi.transAxes)
    ax_kpi.text(0.955, 0.15, "Benchmark", fontsize=7, color=_GREY,
                ha="right", va="center", fontweight="600",
                transform=ax_kpi.transAxes)

    # ── Row 1: Equity curve ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[1])

    # Shade regimes behind the equity curve
    if has_regimes:
        from kel.regimes.visualization import REGIME_COLORS
        _shade_regimes(ax1, regimes, alpha=0.08)

    ax1.plot(result.portfolio_value, color=_BLUE, linewidth=1.6,
             label="Strategy", zorder=3)
    if result.benchmark_value is not None:
        ax1.plot(result.benchmark_value, color=_GREY, linewidth=1.0,
                 label="Benchmark (SPY)", alpha=0.75, zorder=2)

    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"${v:,.0f}" if v >= 1 else f"${v:.2f}"
    ))
    _style_axis(ax1, title="Growth of $100 (log scale)", ylabel="")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9,
               edgecolor=_GRID, fancybox=False)

    # ── Row 2: Drawdown ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[2], sharex=ax1)
    peak = result.portfolio_value.cummax()
    dd = (result.portfolio_value - peak) / peak
    ax2.fill_between(dd.index, dd.values, 0, color=_RED, alpha=0.25, linewidth=0)
    ax2.plot(dd.index, dd.values, color=_RED, linewidth=0.6, alpha=0.7)
    if result.benchmark_value is not None:
        b_peak = result.benchmark_value.cummax()
        b_dd = (result.benchmark_value - b_peak) / b_peak
        ax2.plot(b_dd.index, b_dd.values, color=_GREY, linewidth=0.5, alpha=0.5)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    _style_axis(ax2, title="Underwater (Drawdown)")

    # ── Row 3: Weights ───────────────────────────────────────────
    ax3 = fig.add_subplot(gs[3], sharex=ax1)
    avg_weight = result.weights_history.mean().sort_values(ascending=False)
    top_n = min(10, len(avg_weight[avg_weight > 0.005]))
    top_tickers = avg_weight.head(top_n).index.tolist()
    weights_plot = result.weights_history[top_tickers]

    # Pastel palette for stacked area
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i / top_n) for i in range(top_n)]
    ax3.stackplot(weights_plot.index, weights_plot.T.values,
                  labels=top_tickers, colors=colors, alpha=0.85,
                  linewidth=0.3, edgecolor="white")
    ax3.set_ylim(0, 1)
    ax3.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    _style_axis(ax3, title=f"Portfolio Allocation (top {top_n} holdings)",
                show_xaxis=not has_regimes)
    ax3.legend(loc="upper left", ncol=5, fontsize=7, framealpha=0.9,
               edgecolor=_GRID, fancybox=False, columnspacing=1.0)

    # ── Row 4: Regime timeline ───────────────────────────────────
    if has_regimes:
        from kel.regimes.visualization import REGIME_COLORS
        ax4 = fig.add_subplot(gs[4], sharex=ax1)
        _shade_regimes(ax4, regimes, alpha=0.55)
        _style_axis(ax4, title="Market Regime", show_xaxis=True)
        ax4.set_yticks([])
        handles = [plt.Rectangle((0, 0), 1, 1, fc=REGIME_COLORS.get(r, "#ccc"),
                                 alpha=0.55)
                   for r in sorted(regimes.dropna().unique())]
        ax4.legend(handles, sorted(regimes.dropna().unique()),
                   loc="upper left", ncol=4, fontsize=7,
                   framealpha=0.9, edgecolor=_GRID, fancybox=False)

    # X-axis formatting on the bottom axis
    bottom_ax = ax4 if has_regimes else ax3
    bottom_ax.xaxis.set_major_locator(mdates.YearLocator(2))
    bottom_ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    bottom_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    bottom_ax.tick_params(axis="x", labelsize=8, labelbottom=True)

    return fig


def _shade_regimes(ax, regimes: pd.Series, alpha: float = 0.15):
    """Shade regime backgrounds on an axis."""
    from kel.regimes.visualization import REGIME_COLORS
    for regime in regimes.dropna().unique():
        mask = regimes == regime
        color = REGIME_COLORS.get(regime, "#cccccc")
        ax.fill_between(regimes.index, 0, 1, where=mask,
                        alpha=alpha, color=color,
                        transform=ax.get_xaxis_transform(),
                        linewidth=0)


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
