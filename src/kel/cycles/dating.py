"""Business cycle dating and phase identification."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

logger = logging.getLogger(__name__)


@dataclass
class CycleDating:
    """Detect peaks and troughs in an economic time-series.

    Uses the Bry-Boschan algorithm style approach:
    1. Smooth the series
    2. Identify local extrema
    3. Enforce minimum phase duration
    4. Classify expansion / contraction phases

    Parameters
    ----------
    min_phase_months : int
        Minimum duration of a phase (peak-to-trough or trough-to-peak).
    min_cycle_months : int
        Minimum duration of a full cycle (peak-to-peak or trough-to-trough).
    smoothing_window : int
        Rolling average window for initial smoothing.
    extrema_order : int
        Number of points on each side for local extremum detection.
    """

    min_phase_months: int = 6
    min_cycle_months: int = 15
    smoothing_window: int = 3
    extrema_order: int = 6

    def find_turning_points(self, series: pd.Series) -> pd.DataFrame:
        """Identify peaks and troughs in a monthly time-series.

        Parameters
        ----------
        series : pd.Series
            Monthly-frequency economic indicator (e.g., Industrial Production).

        Returns
        -------
        pd.DataFrame
            Columns: date, type ('peak' or 'trough'), value.
        """
        smoothed = series.rolling(self.smoothing_window, center=True).mean().dropna()
        values = smoothed.values

        # Find local maxima and minima
        peak_idx = argrelextrema(values, np.greater_equal, order=self.extrema_order)[0]
        trough_idx = argrelextrema(values, np.less_equal, order=self.extrema_order)[0]

        # Combine and sort
        turning_points = []
        for idx in peak_idx:
            turning_points.append(
                {"date": smoothed.index[idx], "type": "peak", "value": values[idx]}
            )
        for idx in trough_idx:
            turning_points.append(
                {"date": smoothed.index[idx], "type": "trough", "value": values[idx]}
            )

        if not turning_points:
            logger.info("Found 0 turning points")
            return pd.DataFrame(columns=["date", "type", "value"])

        tp_df = pd.DataFrame(turning_points).sort_values("date").reset_index(drop=True)

        # Enforce alternation (peak must follow trough and vice versa)
        tp_df = self._enforce_alternation(tp_df)

        # Enforce minimum phase length
        tp_df = self._enforce_min_phase(tp_df)

        logger.info("Found %d turning points", len(tp_df))
        return tp_df

    def classify_phases(self, series: pd.Series) -> pd.Series:
        """Label each date as 'expansion' or 'contraction'.

        Returns
        -------
        pd.Series
            Phase labels indexed by date.
        """
        tp = self.find_turning_points(series)
        phases = pd.Series(index=series.index, dtype="object", name="phase")

        for i in range(len(tp) - 1):
            start = tp.iloc[i]
            end = tp.iloc[i + 1]
            mask = (series.index >= start["date"]) & (series.index < end["date"])

            if start["type"] == "trough":
                phases[mask] = "expansion"
            else:
                phases[mask] = "contraction"

        return phases

    def _enforce_alternation(self, tp: pd.DataFrame) -> pd.DataFrame:
        """Ensure peaks and troughs alternate."""
        if tp.empty:
            return tp

        result = [tp.iloc[0]]
        for i in range(1, len(tp)):
            if tp.iloc[i]["type"] != result[-1]["type"]:
                result.append(tp.iloc[i])
            else:
                # Keep the more extreme point
                if tp.iloc[i]["type"] == "peak":
                    if tp.iloc[i]["value"] > result[-1]["value"]:
                        result[-1] = tp.iloc[i]
                else:
                    if tp.iloc[i]["value"] < result[-1]["value"]:
                        result[-1] = tp.iloc[i]

        return pd.DataFrame(result).reset_index(drop=True)

    def _enforce_min_phase(self, tp: pd.DataFrame) -> pd.DataFrame:
        """Remove turning points that create phases shorter than min_phase_months."""
        if len(tp) < 2:
            return tp

        keep = [True] * len(tp)
        for i in range(1, len(tp)):
            diff_months = (tp.iloc[i]["date"] - tp.iloc[i - 1]["date"]).days / 30
            if diff_months < self.min_phase_months:
                keep[i] = False

        return tp[keep].reset_index(drop=True)


@dataclass
class YieldCurveAnalyzer:
    """Analyse the yield curve as a cycle indicator.

    Uses the 10Y-2Y spread as the primary signal, with additional
    analysis of the full term structure.
    """

    inversion_threshold: float = 0.0
    steepening_threshold: float = 1.0

    def classify_curve(self, spread_10y2y: pd.Series) -> pd.Series:
        """Classify yield curve regime.

        Returns
        -------
        pd.Series
            Labels: 'inverted', 'flat', 'normal', 'steep'
        """
        regime = pd.Series(index=spread_10y2y.index, dtype="object", name="curve_regime")
        regime[spread_10y2y < self.inversion_threshold] = "inverted"
        regime[
            (spread_10y2y >= self.inversion_threshold)
            & (spread_10y2y < 0.5)
        ] = "flat"
        regime[
            (spread_10y2y >= 0.5) & (spread_10y2y < self.steepening_threshold)
        ] = "normal"
        regime[spread_10y2y >= self.steepening_threshold] = "steep"
        return regime

    def recession_probability(
        self, spread_10y2y: pd.Series, horizon_months: int = 12
    ) -> pd.Series:
        """Probit-style recession probability from yield curve spread.

        Simple logistic approximation based on historical relationship.
        """
        # Empirical approximation of the Estrella-Mishkin model
        z = -0.5 - 1.5 * spread_10y2y
        prob = 1 / (1 + np.exp(-z))
        return pd.Series(prob, index=spread_10y2y.index, name=f"recession_prob_{horizon_months}m")
