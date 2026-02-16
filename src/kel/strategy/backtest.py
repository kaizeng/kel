"""Portfolio backtesting engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    portfolio_returns: pd.Series
    portfolio_value: pd.Series
    weights_history: pd.DataFrame
    benchmark_returns: pd.Series | None = None
    benchmark_value: pd.Series | None = None
    metrics: dict = field(default_factory=dict)


@dataclass
class Backtester:
    """Simple vectorized backtester for regime-based strategies.

    Parameters
    ----------
    rebalance_frequency : str
        'daily', 'monthly', or 'quarterly'.
    transaction_cost_bps : float
        One-way transaction cost in basis points.
    initial_capital : float
        Starting portfolio value.
    """

    rebalance_frequency: str = "monthly"
    transaction_cost_bps: float = 10.0
    initial_capital: float = 100.0

    def run(
        self,
        returns: pd.DataFrame,
        weights: pd.DataFrame,
        benchmark_returns: pd.Series | None = None,
    ) -> BacktestResult:
        """Execute backtest.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns for all tickers (DatetimeIndex × tickers).
        weights : pd.DataFrame
            Target weights over time (DatetimeIndex × tickers).
        benchmark_returns : pd.Series, optional
            Benchmark daily returns for comparison.

        Returns
        -------
        BacktestResult
        """
        # Align returns and weights
        common_cols = returns.columns.intersection(weights.columns)
        returns = returns[common_cols]
        weights = weights[common_cols]

        common_idx = returns.index.intersection(weights.index)
        returns = returns.loc[common_idx]
        weights = weights.loc[common_idx]

        # Forward-fill weights (regime signals may not change daily)
        weights = weights.ffill().fillna(0)

        # Determine rebalance dates
        rebal_mask = self._rebalance_mask(weights.index)

        # Compute turnover and transaction costs
        weight_changes = weights.diff().abs().sum(axis=1) * rebal_mask
        tc = weight_changes * (self.transaction_cost_bps / 10_000)

        # Portfolio return = sum of weighted asset returns - costs
        port_returns = (returns * weights).sum(axis=1) - tc
        port_returns.name = "portfolio"

        # Cumulative value
        port_value = self.initial_capital * (1 + port_returns).cumprod()

        # Benchmark
        bench_value = None
        if benchmark_returns is not None:
            benchmark_returns = benchmark_returns.reindex(common_idx).fillna(0)
            bench_value = self.initial_capital * (1 + benchmark_returns).cumprod()

        result = BacktestResult(
            portfolio_returns=port_returns,
            portfolio_value=port_value,
            weights_history=weights,
            benchmark_returns=benchmark_returns,
            benchmark_value=bench_value,
        )
        result.metrics = self._compute_metrics(result)
        return result

    def _rebalance_mask(self, index: pd.DatetimeIndex) -> pd.Series:
        """Create a boolean mask for rebalance dates."""
        mask = pd.Series(False, index=index)
        if self.rebalance_frequency == "daily":
            mask[:] = True
        elif self.rebalance_frequency == "monthly":
            mask[index.is_month_start | (index == index[0])] = True
        elif self.rebalance_frequency == "quarterly":
            mask[(index.month.isin([1, 4, 7, 10]) & index.is_month_start)] = True
            mask.iloc[0] = True
        return mask

    def _compute_metrics(self, result: BacktestResult) -> dict:
        """Compute standard performance metrics."""
        r = result.portfolio_returns
        metrics = {}

        # Returns
        total_days = len(r)
        years = total_days / 252
        total_return = result.portfolio_value.iloc[-1] / self.initial_capital - 1
        metrics["total_return"] = total_return
        metrics["cagr"] = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        metrics["annualized_vol"] = r.std() * np.sqrt(252)

        # Risk
        metrics["sharpe_ratio"] = (
            metrics["cagr"] / metrics["annualized_vol"]
            if metrics["annualized_vol"] > 0
            else 0
        )
        metrics["max_drawdown"] = self._max_drawdown(result.portfolio_value)
        metrics["calmar_ratio"] = (
            metrics["cagr"] / abs(metrics["max_drawdown"])
            if metrics["max_drawdown"] != 0
            else 0
        )

        # Vs benchmark
        if result.benchmark_returns is not None:
            b = result.benchmark_returns
            excess = r - b
            metrics["information_ratio"] = (
                excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0
            )
            bench_total = result.benchmark_value.iloc[-1] / self.initial_capital - 1
            metrics["benchmark_total_return"] = bench_total
            metrics["benchmark_cagr"] = (1 + bench_total) ** (1 / years) - 1 if years > 0 else 0
            metrics["excess_cagr"] = metrics["cagr"] - metrics["benchmark_cagr"]

        return metrics

    @staticmethod
    def _max_drawdown(equity_curve: pd.Series) -> float:
        """Compute maximum drawdown from equity curve."""
        peak = equity_curve.cummax()
        drawdown = (equity_curve - peak) / peak
        return drawdown.min()
