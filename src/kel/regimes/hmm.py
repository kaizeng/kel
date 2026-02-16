"""Hidden Markov Model regime detection.

Improvements over the naive approach:
- Default 3 states (bear / neutral / bull) to avoid overfitting & regime
  flickering that plagued the 4-state model.
- Internal z-score standardisation for numerical stability.
- Probability-gated predictions: the regime only changes when the posterior
  probability of the new state exceeds *confidence_threshold* (default 0.70).
  This dramatically cuts turnover and prevents trading on noise.
- Persistence penalty via a minimum-hold filter (*min_hold_days*).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

logger = logging.getLogger(__name__)

# Sensible label sets for different numbers of states
_LABEL_SETS: dict[int, list[str]] = {
    2: ["bear", "bull"],
    3: ["bear", "neutral", "bull"],
    4: ["crisis", "contraction", "recovery", "expansion"],
    5: ["crisis", "contraction", "neutral", "recovery", "expansion"],
    6: ["crisis", "contraction", "stagnation", "neutral", "recovery", "expansion"],
}


@dataclass
class HMMRegimeDetector:
    """Detect economic/market regimes using Gaussian HMM.

    Parameters
    ----------
    n_regimes : int
        Number of hidden states (default **3**: bear / neutral / bull).
    covariance_type : str
        HMM covariance type ('diag' recommended for stability).
    n_iter : int
        Max EM iterations.
    random_state : int
        Random seed for reproducibility.
    confidence_threshold : float
        Minimum posterior probability to accept a regime change.
        Only switch when P(new_regime) > threshold (default 0.70).
    min_hold_days : int
        Minimum days to hold a regime before allowing a switch (default 5).
    """

    n_regimes: int = 3
    covariance_type: str = "diag"
    n_iter: int = 200
    random_state: int = 42
    confidence_threshold: float = 0.70
    min_hold_days: int = 5
    model_: GaussianHMM | None = field(default=None, init=False, repr=False)
    regime_labels_: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _std: np.ndarray | None = field(default=None, init=False, repr=False)

    # ── Internal helpers ─────────────────────────────────────────

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Z-score standardise features for numerical stability."""
        if fit:
            self._mean = X.mean(axis=0)
            self._std = X.std(axis=0)
            self._std[self._std == 0] = 1.0
        return (X - self._mean) / self._std

    # ── Core API ─────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame) -> "HMMRegimeDetector":
        """Fit the HMM on feature matrix *X* (DatetimeIndex × features)."""
        self.model_ = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        X_clean = X.dropna()
        X_scaled = self._standardize(X_clean.values, fit=True)
        self.model_.fit(X_scaled)
        self._label_regimes(X_clean)
        logger.info(
            "HMM fitted: %d regimes, score=%.2f",
            self.n_regimes,
            self.model_.score(X_scaled),
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict regimes with probability gating & persistence filter.

        1. Compute posterior probabilities per state.
        2. Only accept a regime change when max-probability exceeds
           *confidence_threshold*.
        3. Hold the current regime for at least *min_hold_days*.
        """
        assert self.model_ is not None, "Call fit() first."
        X_clean = X.dropna()
        X_scaled = self._standardize(X_clean.values)
        probs = self.model_.predict_proba(X_scaled)

        raw_states = probs.argmax(axis=1)
        max_probs = probs.max(axis=1)

        # Apply probability gating + persistence
        smoothed = np.empty_like(raw_states)
        smoothed[0] = raw_states[0]
        hold_counter = 0
        for i in range(1, len(raw_states)):
            candidate = raw_states[i]
            if (
                candidate != smoothed[i - 1]
                and max_probs[i] >= self.confidence_threshold
                and hold_counter >= self.min_hold_days
            ):
                smoothed[i] = candidate
                hold_counter = 0
            else:
                smoothed[i] = smoothed[i - 1]
                hold_counter += 1

        return pd.Series(smoothed, index=X_clean.index, name="regime")

    def predict_raw(self, X: pd.DataFrame) -> pd.Series:
        """Predict without smoothing (Viterbi-style argmax)."""
        assert self.model_ is not None, "Call fit() first."
        X_clean = X.dropna()
        X_scaled = self._standardize(X_clean.values)
        states = self.model_.predict(X_scaled)
        return pd.Series(states, index=X_clean.index, name="regime")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return posterior probabilities of each regime."""
        assert self.model_ is not None, "Call fit() first."
        X_clean = X.dropna()
        X_scaled = self._standardize(X_clean.values)
        probs = self.model_.predict_proba(X_scaled)
        cols = [f"regime_{i}" for i in range(self.n_regimes)]
        return pd.DataFrame(probs, index=X_clean.index, columns=cols)

    # ── Labelling ────────────────────────────────────────────────

    def _label_regimes(self, X: pd.DataFrame) -> None:
        """Label regimes heuristically by mean return (lowest→bear, highest→bull)."""
        X_scaled = self._standardize(X.values)
        states = self.model_.predict(X_scaled)

        # Use original-scale first feature column as a proxy for "return"
        means = []
        for i in range(self.n_regimes):
            mask = states == i
            means.append(X.values[mask, 0].mean() if mask.any() else 0.0)

        order = np.argsort(means)
        labels = _LABEL_SETS.get(
            self.n_regimes,
            [f"regime_{i}" for i in range(self.n_regimes)],
        )
        self.regime_labels_ = {int(order[i]): labels[i] for i in range(self.n_regimes)}

    # ── Diagnostics ──────────────────────────────────────────────

    def get_regime_summary(self, X: pd.DataFrame) -> pd.DataFrame:
        """Summary statistics per regime."""
        assert self.model_ is not None, "Call fit() first."
        states = self.predict(X)
        X_aligned = X.loc[states.index].copy()
        X_aligned["regime"] = states
        return X_aligned.groupby("regime").agg(["mean", "std", "count"])

    def regime_transition_matrix(self) -> pd.DataFrame:
        """Return the learned transition matrix as a labelled DataFrame."""
        assert self.model_ is not None, "Call fit() first."
        labels = [self.regime_labels_.get(i, f"s{i}") for i in range(self.n_regimes)]
        return pd.DataFrame(
            self.model_.transmat_, index=labels, columns=labels
        )

