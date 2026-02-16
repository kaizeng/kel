"""Leading indicator composite and diffusion indices."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from kel.data.processing import zscore

logger = logging.getLogger(__name__)


def compute_diffusion_index(
    indicators: pd.DataFrame,
    window: int = 6,
) -> pd.Series:
    """Compute a diffusion index: % of indicators with positive momentum.

    Parameters
    ----------
    indicators : pd.DataFrame
        Monthly economic indicators (each column = one series).
    window : int
        Lookback window for computing momentum (months).

    Returns
    -------
    pd.Series
        Diffusion index between 0 and 1.
    """
    momentum = indicators.diff(window)
    positive = (momentum > 0).sum(axis=1)
    total = momentum.notna().sum(axis=1)
    diffusion = positive / total
    diffusion.name = "diffusion_index"
    return diffusion


def composite_leading_index(
    indicators: pd.DataFrame,
    weights: dict[str, float] | None = None,
    zscore_window: int = 120,
) -> pd.Series:
    """Build a composite leading indicator from z-scored components.

    Parameters
    ----------
    indicators : pd.DataFrame
        Raw leading indicators (monthly).
    weights : dict, optional
        Column → weight mapping. Equal weights if None.
    zscore_window : int
        Rolling window for z-score normalisation.

    Returns
    -------
    pd.Series
        Composite leading index.
    """
    z_scored = indicators.apply(lambda col: zscore(col, window=zscore_window))

    if weights is None:
        composite = z_scored.mean(axis=1)
    else:
        w = pd.Series(weights)
        w = w / w.sum()  # normalize
        composite = z_scored[w.index].mul(w).sum(axis=1)

    composite.name = "leading_index"
    return composite


def cycle_clock_position(
    growth_score: pd.Series,
    inflation_score: pd.Series,
) -> pd.DataFrame:
    """Map growth & inflation scores to a 'cycle clock' position.

    Returns DataFrame with columns: angle (radians), quadrant, clock_hour.
    Useful for visualising where we are in the economic cycle.
    """
    angle = np.arctan2(inflation_score, growth_score)

    quadrant = pd.Series(index=growth_score.index, dtype="object")
    quadrant[(growth_score > 0) & (inflation_score <= 0)] = "Q1_goldilocks"
    quadrant[(growth_score > 0) & (inflation_score > 0)] = "Q2_reflation"
    quadrant[(growth_score <= 0) & (inflation_score > 0)] = "Q3_stagflation"
    quadrant[(growth_score <= 0) & (inflation_score <= 0)] = "Q4_contraction"

    # Map angle to clock hours (12 o'clock = top = growth peak)
    clock_hour = ((angle + np.pi) / (2 * np.pi) * 12) % 12

    return pd.DataFrame(
        {
            "angle": angle,
            "quadrant": quadrant,
            "clock_hour": clock_hour,
        }
    )
