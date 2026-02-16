"""One-call regime prediction & ETF recommendation API.

Usage
-----
>>> from kel.api import RegimeAdvisor
>>> advisor = RegimeAdvisor(version="v2")   # broad asset-class ETFs
>>> advisor.predict("2026-02-15")
RegimePrediction(
    date='2026-02-14',
    regime='bull',
    confidence=0.87,
    probabilities={'bear': 0.05, 'neutral': 0.08, 'bull': 0.87},
    holdings={'SPY': 0.30, 'QQQ': 0.15, ...},
)

>>> advisor_v3 = RegimeAdvisor(version="v3") # sector/thematic ETFs
>>> advisor_v3.predict("2026-02-15")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from kel.data.etf import fetch_etf_prices
from kel.regimes.features import build_regime_features
from kel.regimes.hmm import HMMRegimeDetector
from kel.strategy.allocation import RegimeAllocator, get_etf_universe

logger = logging.getLogger(__name__)


# ── Result container ─────────────────────────────────────────────

@dataclass
class RegimePrediction:
    """Container for a single-date regime prediction."""

    date: str
    """Effective market date (last trading day ≤ requested date)."""

    regime: str
    """Predicted regime label (e.g. 'bear', 'neutral', 'bull')."""

    confidence: float
    """Posterior probability of the predicted regime (0–1)."""

    probabilities: dict[str, float]
    """Posterior probabilities for every regime."""

    holdings: dict[str, float]
    """Recommended ETF holdings {ticker: weight}."""

    def __repr__(self) -> str:
        top = sorted(self.holdings.items(), key=lambda x: -x[1])
        top_str = ", ".join(f"{t} {w:.0%}" for t, w in top[:5])
        return (
            f"RegimePrediction(date='{self.date}', regime='{self.regime}', "
            f"confidence={self.confidence:.2f}, top=[{top_str}])"
        )

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"Date:       {self.date}",
            f"Regime:     {self.regime.upper()}  (confidence {self.confidence:.1%})",
            "",
            "Regime Probabilities:",
        ]
        for label, p in sorted(self.probabilities.items()):
            bar = "█" * int(p * 30)
            lines.append(f"  {label:>8s}  {p:5.1%}  {bar}")
        lines.append("")
        lines.append("Recommended Holdings:")
        for ticker, w in sorted(self.holdings.items(), key=lambda x: -x[1]):
            if w > 0:
                lines.append(f"  {ticker:<6s}  {w:5.1%}")
        return "\n".join(lines)


# ── Main advisor class ───────────────────────────────────────────

@dataclass
class RegimeAdvisor:
    """High-level API: give a date, get regime + recommended ETF weights.

    Parameters
    ----------
    version : str
        Strategy version: ``"v2"`` (broad asset-class ETFs) or
        ``"v3"`` (sector/thematic ETFs).
    n_regimes : int
        Number of HMM states (default 3: bear / neutral / bull).
    confidence_threshold : float
        Minimum posterior probability to accept a regime switch.
    min_hold_days : int
        Persistence filter — minimum days before switching regime.
    ticker : str
        Primary equity ticker for feature construction.
    """

    version: str = "v2"
    n_regimes: int = 3
    confidence_threshold: float = 0.70
    min_hold_days: int = 5
    ticker: str = "SPY"

    # Private — populated by .fit()
    _prices: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _features: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _detector: HMMRegimeDetector | None = field(default=None, init=False, repr=False)
    _allocator: RegimeAllocator | None = field(default=None, init=False, repr=False)
    _regimes: pd.Series | None = field(default=None, init=False, repr=False)
    _proba: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    # ── Setup ────────────────────────────────────────────────────

    def fit(self, prices: pd.DataFrame | None = None) -> "RegimeAdvisor":
        """Load data, build features, fit HMM, and pre-compute regime series.

        Parameters
        ----------
        prices : pd.DataFrame, optional
            Pre-loaded price matrix (DatetimeIndex × tickers).
            If *None*, prices are fetched via ``fetch_etf_prices()``.

        Returns
        -------
        RegimeAdvisor
            Self (for chaining).
        """
        # 1. Prices
        if prices is not None:
            self._prices = prices
        else:
            tickers = get_etf_universe(self.version)
            logger.info("Fetching ETF prices for %s (%d tickers) …",
                        self.version.upper(), len(tickers))
            self._prices = fetch_etf_prices(tickers=tickers)

        # 2. Features
        self._features = build_regime_features(self._prices, ticker=self.ticker)
        logger.info("Feature matrix: %s", self._features.shape)

        # 3. HMM
        self._detector = HMMRegimeDetector(
            n_regimes=self.n_regimes,
            confidence_threshold=self.confidence_threshold,
            min_hold_days=self.min_hold_days,
        )
        self._detector.fit(self._features)

        # 4. Full-sample regime series + probabilities
        self._regimes = self._detector.predict(self._features).map(
            self._detector.regime_labels_
        )
        self._proba = self._detector.predict_proba(self._features)
        # Rename probability columns to regime labels
        label_map = {
            f"regime_{k}": v for k, v in self._detector.regime_labels_.items()
        }
        self._proba = self._proba.rename(columns=label_map)

        # 5. Allocator
        self._allocator = RegimeAllocator(version=self.version)

        self._fitted = True
        logger.info("RegimeAdvisor fitted — %d observations", len(self._regimes))
        return self

    # ── Prediction ───────────────────────────────────────────────

    def predict(self, query_date: str | date | datetime | None = None) -> RegimePrediction:
        """Predict the regime and recommended holdings for a given date.

        Parameters
        ----------
        query_date : str | date | datetime, optional
            The date to query (YYYY-MM-DD).  Defaults to the latest
            available trading day.  If the exact date is not a trading
            day, the most recent prior trading day is used.

        Returns
        -------
        RegimePrediction
        """
        if not self._fitted:
            self.fit()

        # Resolve date
        if query_date is None:
            effective_date = self._regimes.index[-1]
        else:
            query_ts = pd.Timestamp(query_date)
            # Find last trading day ≤ query_date
            mask = self._regimes.index <= query_ts
            if not mask.any():
                raise ValueError(
                    f"No data available on or before {query_date}.  "
                    f"Earliest date: {self._regimes.index[0].date()}"
                )
            effective_date = self._regimes.index[mask][-1]

        # Regime
        regime = self._regimes.loc[effective_date]

        # Probabilities
        prob_row = self._proba.loc[effective_date]
        probabilities = prob_row.to_dict()
        confidence = prob_row.max()

        # Holdings
        weights = self._allocator.get_weights(regime)
        holdings = {t: round(w, 4) for t, w in weights.items() if w > 0}

        return RegimePrediction(
            date=str(effective_date.date()),
            regime=regime,
            confidence=round(float(confidence), 4),
            probabilities={k: round(float(v), 4) for k, v in probabilities.items()},
            holdings=holdings,
        )

    def predict_range(
        self,
        start: str | date,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """Return regime predictions for every trading day in a date range.

        Parameters
        ----------
        start, end : str | date
            Date range.  *end* defaults to latest available.

        Returns
        -------
        pd.DataFrame
            Columns: date, regime, confidence, + one column per regime
            probability, + one column per ETF weight.
        """
        if not self._fitted:
            self.fit()

        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end else self._regimes.index[-1]

        mask = (self._regimes.index >= start_ts) & (self._regimes.index <= end_ts)
        dates = self._regimes.index[mask]

        rows = []
        for dt in dates:
            pred = self.predict(dt)
            row = {
                "date": pred.date,
                "regime": pred.regime,
                "confidence": pred.confidence,
            }
            row.update({f"P({k})": v for k, v in pred.probabilities.items()})
            row.update(pred.holdings)
            rows.append(row)

        return pd.DataFrame(rows)

    # ── Convenience ──────────────────────────────────────────────

    def regime_history(self) -> pd.Series:
        """Return the full regime time-series."""
        if not self._fitted:
            self.fit()
        return self._regimes.copy()

    def transition_matrix(self) -> pd.DataFrame:
        """Return the learned HMM transition matrix."""
        if not self._fitted:
            self.fit()
        return self._detector.regime_transition_matrix()
