# V2 Technical Notes — Regime-Aware ETF Strategy

> KEL Research · February 2026

---

## 1. Motivation: Diagnosing V1 Failure Modes

The v1 strategy paired a 4-state Gaussian HMM with a return-and-volatility
feature set ("return_21d", "volatility").  Three structural flaws caused a
Sharpe of 0.35 and a Calmar of 0.10:

| Failure Mode | Root Cause | Symptom |
|---|---|---|
| **Low-Volatility Trap** | Raw annualised vol dominated the feature space; any vol spike triggered a crisis classification | 64% of all trading days classified as crisis or contraction |
| **Regime Flickering** | 4 states over-segmented the return distribution; posterior probabilities oscillated near decision boundaries | High turnover → transaction-cost drag (10 bps × many rebalances) |
| **TLT Duration Trap** | Defensive regimes allocated 25% TLT; equity-bond correlation turned positive in rate-driven selloffs (2022-style) | Drawdown *amplified* rather than hedged during rising-rate bear markets |

The v2 redesign addresses each of these at the feature, model, signal, and
allocation layers.

---

## 2. Feature Engineering (`kel.regimes.features`)

### 2.1 Design Principle

All features are rolling z-scored before being passed to the HMM.  This
prevents any single feature from dominating the emission distributions
and avoids the covariance-matrix degeneracy that caused `LinAlgError` in v1
(the "positive-definite" crash).

### 2.2 Feature Catalogue

The function `build_regime_features(prices, ticker, macro, ...)` produces
up to 8 features grouped into three tiers:

#### Tier 1 — Price-Based (always available)

| Feature | Computation | Rationale |
|---|---|---|
| `return_short` | $\bar{r}_{t}^{(21)} = \frac{1}{21}\sum_{i=0}^{20} r_{t-i}$ | Smoothed daily return captures trend direction |
| `vol_short` | $\sigma_{t}^{(21)} = \text{std}(r_{t-20:t}) \times \sqrt{252}$ | Annualised short-horizon volatility |
| `vol_trend` | $\sigma_{t}^{(21)} / \sigma_{t}^{(63)}$ | Ratio > 1 ⇒ volatility is *rising* (panic); ratio < 1 ⇒ falling (stabilising).  This single feature breaks the Low-Vol Trap by distinguishing "high but falling" (recovery) from "high and rising" (crisis). |
| `momentum` | $\Delta p_{t}^{(63)} = (P_t - P_{t-63}) / P_{t-63}$ | 63-day cumulative return; captures medium-term trend |
| `ret_vol_ratio` | $\bar{r}_{t}^{(21)} / \sigma_{t}^{(21)}$ | Local Sharpe proxy; positive in healthy expansions even when vol is elevated |

#### Tier 2 — Cross-Asset (when TLT / HYG / IEF in price DataFrame)

| Feature | Computation | Rationale |
|---|---|---|
| `equity_bond_corr` | $\rho_{63}(\text{SPY}, \text{TLT})$ | Rolling 63-day correlation.  Turns positive in rate-driven selloffs (2022), signalling that duration is *not* a hedge — the key input the v1 allocator lacked. |
| `credit_spread` | $\bar{r}_{21}^{\text{HYG}} - \bar{r}_{21}^{\text{IEF}}$ | Return differential proxies for high-yield OAS widening/tightening.  Widens before equity drawdowns. |

#### Tier 3 — Macro (when FRED `macro` DataFrame supplied)

| Feature | Computation | Rationale |
|---|---|---|
| `yield_spread` | T10Y2Y (10Y − 2Y Treasury yield) | Classic recession predictor; inverted curve signals incoming contraction |

### 2.3 Z-Score Normalisation

Every feature column is transformed by a 252-day rolling z-score:

$$
z_{t,j} = \frac{x_{t,j} - \mu_{t,j}^{(252)}}{\sigma_{t,j}^{(252)}}
$$

with `min_periods = 126` (half-year) to avoid warm-up distortion.  Infinities
(from zero-std columns) are replaced with NaN and the row is dropped.

This ensures the HMM's diagonal Gaussian emissions see unit-variance,
zero-mean inputs regardless of scale differences between return (~0.001) and
correlation (~0.5).

---

## 3. HMM Architecture (`kel.regimes.hmm`)

### 3.1 State Reduction: 4 → 3

The v2 default uses **3 hidden states** labelled heuristically as
**bear**, **neutral**, **bull** by sorting states on mean `return_short`.

Why not 4 or 2:
- **4 states** over-segments; the "recovery" and "expansion" states in v1 had
  nearly identical emission means and frequently collapsed into each other.
- **2 states** under-segments; it cannot distinguish a sideways/range-bound
  market from a trending bull.
- **3 states** balances expressiveness with stability.  The learned transition
  matrix shows persistence probabilities of 92–96% on the diagonal, confirming
  that the states are well-separated.

### 3.2 Covariance Type: `"diag"`

V1 used `covariance_type="full"`, which estimates $O(d^2)$ parameters per
state.  With $d = 7$ features and only ~4 600 observations, the full
covariance matrices frequently became numerically ill-conditioned (the
`'covars' must be symmetric, positive-definite'` crash).

Diagonal covariance assumes feature independence *within* each state,
reducing parameters from 28 to 7 per state.  Cross-feature dependencies
are captured implicitly through the engineered features (e.g., `vol_trend`
already encodes the vol-short / vol-long relationship).

### 3.3 Internal Z-Score Standardisation

Before fitting, the detector computes per-feature mean and std from the
training data:

```python
def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
    if fit:
        self._mean = X.mean(axis=0)
        self._std  = X.std(axis=0)
        self._std[self._std == 0] = 1.0
    return (X - self._mean) / self._std
```

This is applied to both `fit()` and `predict()` to keep emission likelihoods
numerically stable, independent of the rolling z-score applied upstream.

### 3.4 Probability-Gated Prediction

The core v2 innovation.  Instead of the Viterbi hard-assignment
(`model_.predict`), v2 computes posterior probabilities
(`model_.predict_proba`) and applies a two-gate filter:

```
for each day t:
    candidate = argmax P(state | X_t)
    if candidate ≠ current_state
       AND P(candidate) ≥ confidence_threshold   # gate 1
       AND hold_counter ≥ min_hold_days:          # gate 2
        switch to candidate
        reset hold_counter
    else:
        stay in current state
        increment hold_counter
```

**Gate 1 — Confidence Threshold (default 0.70):**
Only accept a regime change when the model is ≥ 70% confident in the new
state.  This filters out the many days when posterior mass is split nearly
evenly between two states — precisely the boundary oscillations that caused
v1's high turnover.

**Gate 2 — Minimum Hold Period (default 5 days):**
Even with high confidence, refuse to switch within the first 5 trading days
of a regime.  This acts as a debounce filter, preventing the strategy from
rebalancing into a regime that only lasts a day or two before reverting.

The combined effect:
- v1 produced ~200+ regime switches over the sample.
- v2 produces far fewer, longer-duration regime blocks.
- Transaction-cost drag is cut proportionally.

The raw (unsmoothed) Viterbi path is still available via `predict_raw()` for
diagnostic comparison.

### 3.5 Regime Labelling

States are labelled automatically by sorting on the mean of the first
feature column (`return_short`) for observations assigned to each state:

```
order = argsort([mean(X[state == i, 0]) for i in range(n_states)])
labels = ["bear", "neutral", "bull"]  # pre-defined per n_regimes
```

This ensures "bear" always maps to the state with the most negative average
return, regardless of which internal state index the EM algorithm assigns.

### 3.6 Transition Matrix

The learned transition matrix $A$ is exposed via
`detector.regime_transition_matrix()`.  Typical output:

|           | bull   | bear   | neutral |
|-----------|--------|--------|---------|
| **bull**  | 0.943  | 0.002  | 0.055   |
| **bear**  | 0.017  | 0.957  | 0.026   |
| **neutral** | 0.047 | 0.028 | 0.925  |

High diagonal dominance (92–96%) confirms regime persistence.  Bull → bear
transitions are extremely rare (0.2%); the model typically routes through
neutral first, which is intuitively correct.

---

## 4. Allocation Design (`kel.strategy.allocation`)

### 4.1 Three-Regime Philosophy

| Regime | Equity Exposure | Duration Exposure | Alternatives | Design Intent |
|---|---|---|---|---|
| **Bear** | 0% | Low (SHY 25%, IEF 10%, TLT 5%) | DBMF 15%, DBC 10%, BTAL 10%, GLD 20% | Survive drawdowns; avoid TLT duration trap; use truly uncorrelated assets |
| **Neutral** | ~35% (SPY 20%, VIG 10%, EFA 5%) | Medium (AGG 15%, IEF 10%) | GLD 10%, DBC 5%, DBMF 5% | Balanced 60/40-ish; harvest carry and income |
| **Bull** | ~70% (SPY 30%, QQQ 15%, IWM 5%, EFA 10%, EEM 10%) | Low (AGG 5%, TIP 5%) | VNQ 10%, HYG 5%, GLD 5% | Maximum equity participation; growth + EM tilt |

### 4.2 TLT Trap Fix

V1's bear allocation held 25% TLT.  During the 2022 drawdown, TLT fell
~30% as rates spiked — the "hedge" added to portfolio losses.

V2 slashes TLT to 5% in bear, replacing it with:
- **DBMF (15%):** Managed futures historically exhibit positive convexity in
  crisis periods (trend-following captures both equity and bond selloffs).
- **DBC (10%):** Commodity basket provides inflation protection and low
  equity correlation.
- **BTAL (10%):** Anti-beta strategy goes long low-vol / short high-vol,
  profiting when speculative names sell off.

### 4.3 Transition Blending

The `RegimeAllocator` applies rolling-mean smoothing over `transition_blend`
days (default 5) when generating weight time-series.  This prevents abrupt
100%-rebalance jumps between regimes, reducing both implementation slippage
and turnover cost.

---

## 5. Backtesting Methodology

### 5.1 Engine

`Backtester` is a vectorized daily backtester:

$$
r_t^{\text{port}} = \sum_{j} w_{t,j} \cdot r_{t,j} - \text{TC}_t
$$

where

$$
\text{TC}_t = \mathbf{1}_{\text{rebal}}(t) \cdot \sum_j |w_{t,j} - w_{t-1,j}| \cdot c
$$

with $c = 10\text{ bps}$ and $\mathbf{1}_{\text{rebal}}$ a monthly mask.

### 5.2 Performance Metrics

| Metric | Formula |
|---|---|
| `cagr` | $(V_T / V_0)^{252/N} - 1$ |
| `annualized_vol` | $\text{std}(r) \times \sqrt{252}$ |
| `sharpe_ratio` | $\text{CAGR} / \sigma_{\text{ann}}$ (zero risk-free approximation) |
| `max_drawdown` | $\min_t \left( \frac{V_t - \max_{s \le t} V_s}{\max_{s \le t} V_s} \right)$ |
| `calmar_ratio` | $\text{CAGR} / |\text{MaxDD}|$ |
| `information_ratio` | $\frac{\bar{e}}{\sigma_e} \sqrt{252}$ where $e_t = r_t^{\text{port}} - r_t^{\text{bench}}$ |

---

## 6. Results Comparison

### 6.1 Summary Table

| Metric | v1 | v2 | Δ |
|---|---|---|---|
| Total Return | 255.5% | 427.5% | +172 pp |
| CAGR | 3.93% | 9.54% | +5.61 pp |
| Annualised Vol | 11.12% | 9.26% | −1.86 pp |
| Sharpe Ratio | 0.35 | **1.03** | +0.68 |
| Max Drawdown | −40.1% | **−19.3%** | +20.8 pp |
| Calmar Ratio | 0.10 | **0.49** | +0.39 |
| Benchmark CAGR | 10.64% | 10.69% | — |
| Excess CAGR | −6.71% | −1.15% | +5.56 pp |
| Information Ratio | −0.55 | −0.15 | +0.40 |

### 6.2 Regime Distribution

| Regime | v1 Days (%) | v2 Days (%) |
|---|---|---|
| Defensive (bear / crisis+contraction) | 5 339 (64%) | 1 175 (26%) |
| Transitional (neutral / recovery) | 1 985 (24%) | 1 676 (36%) |
| Risk-On (bull / expansion) | 973 (12%) | 1 746 (38%) |

The fix is dramatic: v1 spent only 12% of the time in risk-on mode; v2
spends 38% — much closer to the empirical reality that equity markets trend
upward ~60–70% of the time.

### 6.3 Attribution

The 5.61 pp CAGR improvement decomposes roughly as:

1. **Regime rebalancing** (~3.5 pp): More time in equity-overweight bull
   allocation directly captures more of SPY's upward drift.
2. **Drawdown reduction** (~1.5 pp): Smaller drawdowns mean less capital
   destruction to recover from (the compounding benefit of avoiding −40%
   and only experiencing −19%).
3. **Lower turnover** (~0.6 pp): Probability gating + persistence filter
   eliminate many round-trip rebalances that each cost 10 bps.

---

## 7. Known Limitations & Future Work

### 7.1 Current Limitations

- **Look-ahead bias in labelling:** Regime labels are assigned using
  full-sample mean returns per state.  An out-of-sample / expanding-window
  labelling scheme would be more rigorous.
- **Static allocations:** Portfolio weights within each regime are fixed;
  no intra-regime optimisation (e.g., mean-variance or risk-parity) is
  performed.
- **No risk-free rate adjustment:** The Sharpe ratio uses CAGR / vol
  rather than excess-over-risk-free, overstating risk-adjusted returns in
  high-rate environments.
- **Transaction cost model:** Flat 10 bps per unit turnover; does not
  account for bid-ask spreads, market impact, or ETF creation/redemption
  costs.
- **Regime assignment lag:** Rolling features with $w = 63$ days introduce
  a 3-month look-back lag; the model can only detect a regime change after
  it has partially unfolded.

### 7.2 Potential Extensions

| Extension | Expected Impact |
|---|---|
| **Expanding-window or walk-forward fit** | Eliminates full-sample look-ahead; tests genuine predictive power |
| **VIX term structure** (VIX − VIX3M) | Directly measures contango/backwardation; superior panic signal vs implied-vol level |
| **Intra-regime risk-parity** | Adaptive weight sizing within each regime based on trailing covariance |
| **Macro overlay (FRED)** | Yield spread, PMI, LEI as additional HMM features for earlier turning-point detection |
| **Bayesian state estimation** | Replace point-estimate gating with a full posterior update (online filtering) for smoother regime transitions |
| **Ensemble regime classifier** | Combine HMM + rule-based (Growth × Inflation quadrant) + yield-curve signals for higher-confidence regime calls |

---

## 8. Configuration Reference

All v2 parameters are centralised in `config/settings.yaml`:

```yaml
regime_detection:
  hmm:
    n_regimes: 3
    covariance_type: "diag"
    n_iter: 200
    random_state: 42
    confidence_threshold: 0.70
    min_hold_days: 5
  features:
    window_short: 21
    window_long: 63
    zscore_lookback: 252

strategy:
  rebalance_frequency: "monthly"
  transaction_cost_bps: 10
  benchmark: "SPY"
```

## 9. Source File Map

| Module | File | Purpose |
|---|---|---|
| Feature builder | `src/kel/regimes/features.py` | `build_regime_features()` — enriched feature matrix |
| HMM detector | `src/kel/regimes/hmm.py` | `HMMRegimeDetector` — fit, predict with gating, diagnostics |
| Allocator | `src/kel/strategy/allocation.py` | `RegimeAllocator` + `DEFAULT_REGIME_ALLOCATIONS` (3-regime) |
| Backtester | `src/kel/strategy/backtest.py` | `Backtester.run()` — vectorized daily engine |
| Analytics | `src/kel/strategy/analytics.py` | `performance_summary`, `plot_backtest`, `monthly_returns_heatmap` |
| Notebook | `notebooks/04_strategy_backtest.ipynb` | End-to-end pipeline: features → HMM → allocation → backtest |
