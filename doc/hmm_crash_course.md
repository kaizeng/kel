# Hidden Markov Models for Market Regime Detection — A Crash Course

> KEL Research · February 2026

---

## Table of Contents

1. [The Core Intuition](#1-the-core-intuition)
2. [Markov Chains — The Visible Version](#2-markov-chains--the-visible-version)
3. [What Makes It "Hidden"?](#3-what-makes-it-hidden)
4. [The Three HMM Parameters](#4-the-three-hmm-parameters)
5. [The Three Fundamental Problems](#5-the-three-fundamental-problems)
6. [From Theory to Markets](#6-from-theory-to-markets)
7. [Walking Through a Concrete Example](#7-walking-through-a-concrete-example)
8. [Why Not Just Use Volatility Thresholds?](#8-why-not-just-use-volatility-thresholds)
9. [Practical Pitfalls](#9-practical-pitfalls)
10. [How KEL Implements It](#10-how-kel-implements-it)
11. [Glossary](#11-glossary)
12. [Further Reading](#12-further-reading)

---

## 1. The Core Intuition

Imagine the stock market has a "mood" each day — let's call it **bear**,
**neutral**, or **bull**.  You can't directly observe this mood.  What you
*can* observe are measurable things: daily returns, volatility, correlations.
These observables behave differently depending on which mood the market is in.

A **Hidden Markov Model (HMM)** is a statistical tool that:
1. Assumes there is a hidden "state" (the mood) driving what you observe.
2. Learns the statistical fingerprint of each state from historical data.
3. Infers which state the market is most likely in today, given what you've
   observed.

Think of it like diagnosing a patient:
- The **disease** (hidden state) is not directly visible.
- The **symptoms** (observations) are measurable.
- A doctor uses the pattern of symptoms plus knowledge of disease behaviour
  to infer the most likely diagnosis.

---

## 2. Markov Chains — The Visible Version

Before the "hidden" part, let's understand a plain **Markov chain**.

A Markov chain is a sequence of states where the probability of moving to
the next state depends *only* on the current state — not on the history.
This is called the **Markov property** (memorylessness).

### Example: Weather

Suppose weather has two states: ☀️ Sunny and 🌧️ Rainy.

| From \ To | Sunny | Rainy |
|---|---|---|
| **Sunny** | 0.80 | 0.20 |
| **Rainy** | 0.40 | 0.60 |

Reading the table:
- If today is sunny, there's an 80% chance tomorrow is sunny and 20% chance
  of rain.
- If today is rainy, there's a 40% chance tomorrow is sunny and 60% chance
  it stays rainy.

This table is called the **transition matrix** $A$.  Each row sums to 1.

Key property: **persistence**.  Notice how the diagonal values (0.80, 0.60)
are the largest — states tend to stick around.  This is exactly what we see
in markets: bull markets persist, bear markets persist, and transitions
happen relatively rarely.

---

## 3. What Makes It "Hidden"?

In a regular Markov chain, you can directly see which state you're in.  In a
**Hidden** Markov Model, you **cannot**.  Instead:

- There is a sequence of **hidden states** $S_1, S_2, \ldots, S_T$ evolving
  according to a Markov chain.
- At each time step, the hidden state **emits** an **observation** $O_t$
  drawn from a probability distribution that depends on the current state.

You only see the observations.  You must *infer* the hidden states.

### The Weather Analogy (Extended)

Imagine you're locked in a windowless room.  You can't see the weather
outside.  But your friend sends you a number each day: the number of
ice-cream cones sold at the stand across the street.

- On **sunny** days, ice-cream sales are high (mean = 100, std = 20).
- On **rainy** days, ice-cream sales are low (mean = 30, std = 10).

Given a sequence of ice-cream sales [95, 102, 35, 28, 88, ...], you can
work backward to figure out which days were probably sunny and which were
rainy.  That's exactly what an HMM does.

### Diagram

```
Hidden states:    [Bull] ——→ [Bull] ——→ [Bear] ——→ [Bear] ——→ [Bull]
                    |           |          |          |          |
                    ↓           ↓          ↓          ↓          ↓
Observations:    +1.2%       +0.8%      -2.1%      -0.5%      +1.5%
                (high ret)  (high ret) (low ret)  (low ret)  (high ret)

You see:         ✓           ✓          ✓          ✓          ✓
You don't see:   ✗           ✗          ✗          ✗          ✗
```

---

## 4. The Three HMM Parameters

An HMM is fully specified by three things, often written as $\lambda = (\pi, A, B)$:

### 4.1 Initial State Distribution — $\pi$

A vector of probabilities for starting in each state:

$$
\pi = [\pi_1, \pi_2, \ldots, \pi_N], \quad \sum_i \pi_i = 1
$$

Example with 3 states: $\pi = [0.2, 0.5, 0.3]$ means 20% chance of starting
in bear, 50% in neutral, 30% in bull.

### 4.2 Transition Matrix — $A$

An $N \times N$ matrix where $a_{ij}$ is the probability of moving from state
$i$ to state $j$:

$$
A = \begin{bmatrix}
a_{11} & a_{12} & a_{13} \\
a_{21} & a_{22} & a_{23} \\
a_{31} & a_{32} & a_{33}
\end{bmatrix}
$$

Each row sums to 1.  For market regimes this typically looks like:

$$
A = \begin{bmatrix}
0.95 & 0.03 & 0.02 \\
0.02 & 0.93 & 0.05 \\
0.01 & 0.04 & 0.95
\end{bmatrix}
$$

The high diagonal values (0.93–0.95) mean regimes are **persistent** — once
you're in a bull market, you tend to stay there.  Transitions are rare events.

### 4.3 Emission Distributions — $B$

The probability of observing a particular value given the current hidden
state.  For financial data, we typically use **Gaussian (normal) distributions**:

$$
b_i(O_t) = \mathcal{N}(O_t \;|\; \mu_i, \Sigma_i)
$$

Each state $i$ has its own mean vector $\mu_i$ and covariance matrix $\Sigma_i$.

**Example with 1D observations (just returns):**

| State | Mean Return | Std Dev | Interpretation |
|---|---|---|---|
| Bear | −0.08% / day | 2.5% | Negative drift, high volatility |
| Neutral | +0.03% / day | 0.9% | Modest return, moderate vol |
| Bull | +0.07% / day | 0.7% | Positive drift, low volatility |

**With multi-dimensional observations** (e.g., return + vol + momentum), each
state has a multi-dimensional Gaussian — the model learns both the mean
*and* the spread of each feature in each regime.

---

## 5. The Three Fundamental Problems

HMMs solve three canonical problems.  Understanding these clarifies what happens
under the hood.

### Problem 1: Evaluation — "How likely is this data?"

> Given parameters $\lambda$ and observations $O_1, \ldots, O_T$, compute
> $P(O \,|\, \lambda)$.

**Algorithm:** Forward algorithm.

**Use case:** Model comparison — which HMM (3-state vs. 4-state) fits the
data better?

### Problem 2: Decoding — "What states produced this data?"

> Given $\lambda$ and $O_1, \ldots, O_T$, find the most likely hidden state
> sequence $S_1^*, \ldots, S_T^*$.

**Algorithm:** Viterbi algorithm (finds the single best path) or
Forward-Backward algorithm (computes posterior probability of each state at
each time step).

**Use case:** *This is the one we care about most* — determining which regime
the market is in on each day.

### Problem 3: Learning — "What are the best parameters?"

> Given only observations $O_1, \ldots, O_T$, find $\lambda^* = (\pi^*, A^*, B^*)$
> that maximise $P(O \,|\, \lambda)$.

**Algorithm:** Baum-Welch algorithm (a special case of Expectation-Maximisation / EM).

**Use case:** Training the model on historical market data to learn the
regime characteristics *from scratch* — you don't need to label any data.

The EM process iterates between two steps:
1. **E-step:** Given current parameters, compute the expected hidden-state
   assignments (soft probabilities for each observation).
2. **M-step:** Given those assignments, re-estimate $\pi$, $A$, and $B$ to
   maximise likelihood.

Repeat until convergence.

This is **unsupervised learning** — the model discovers regime structure on
its own, without you telling it which days are "bear" or "bull."

---

## 6. From Theory to Markets

### 6.1 Why HMMs Are a Natural Fit for Markets

Markets exhibit characteristics that map directly onto HMM assumptions:

| Market Reality | HMM Assumption |
|---|---|
| Markets have "moods" — risk-on, risk-off, transition | Finite number of hidden states |
| Moods tend to persist (bull runs, bear spirals) | High diagonal in transition matrix |
| Returns/vol/correlations differ across moods | Different emission distributions per state |
| We can't directly observe the mood | States are hidden |
| Tomorrow's mood depends mostly on today's | Markov property (approximate) |

### 6.2 What the HMM Learns from Market Data

When you fit a Gaussian HMM on market features, the EM algorithm
automatically discovers:

**Distinct statistical "fingerprints" per regime:**

| What the Model Learns | Bear Regime | Neutral Regime | Bull Regime |
|---|---|---|---|
| Average return | Negative | Near zero | Positive |
| Volatility | High | Medium | Low-to-medium |
| Momentum | Negative | Mixed | Positive |
| Equity-bond correlation | May be positive (rate shocks) | Near zero | Negative (flight to safety works) |

**Transition dynamics:**
- How frequently each regime transitions to another
- Which transitions are common (bull → neutral) vs. rare (bull → bear)

**Regime probabilities:**
- For any given day, the posterior probability that the market is in each
  regime: e.g., $P(\text{bull}) = 0.82,\; P(\text{neutral}) = 0.15,\; P(\text{bear}) = 0.03$.

### 6.3 The Trading Application

Once you know (probabilistically) which regime you're in, you can **adjust
your portfolio accordingly**:

```
if regime == "bull":
    overweight equities, growth, emerging markets
elif regime == "neutral":
    balanced allocation, diversify across asset classes
elif regime == "bear":
    shift to treasuries, gold, managed futures, reduce equity
```

The strategy's edge comes from *rotating allocations before* a drawdown
fully materialises, rather than riding it all the way down with a static
60/40 portfolio.

---

## 7. Walking Through a Concrete Example

Let's trace through what happens when KEL processes market data.

### Step 1: Prepare Features

From daily SPY prices, we compute:
```
Day    Return   Vol(21d)  Momentum(63d)  Vol_Trend  ...
2024-01-02  +0.12%   12.3%     +8.5%        0.92
2024-01-03  −0.45%   12.5%     +8.2%        0.94
2024-01-04  +0.33%   12.4%     +7.8%        0.93
...
```

All features are rolling z-scored so they're on the same scale (~N(0,1)).

### Step 2: Fit the HMM (Training)

The Baum-Welch algorithm iterates over the data (200 iterations max) and
converges on:

- **3 Gaussian distributions** (one per state), each describing the typical
  "shape" of the z-scored features in that regime.
- **A 3×3 transition matrix** describing regime switching probabilities.
- **An initial state vector** $\pi$.

### Step 3: Decode States (Inference)

For each day, compute posterior probabilities:

```
Day          P(bear)  P(neutral)  P(bull)  → Assigned State
2024-01-02    0.02      0.15       0.83       bull
2024-01-03    0.05      0.22       0.73       bull
2024-01-04    0.03      0.18       0.79       bull
...
2024-03-15    0.12      0.65       0.23       neutral
...
2024-06-01    0.71      0.22       0.07       bear
```

### Step 4: Apply Gating (KEL-specific)

KEL adds a confidence filter: only switch regime if the new state's
posterior probability exceeds 70% **and** you've been in the current regime
for at least 5 days.

Without gating:
```
Day 100: bull (P=0.74) → bull
Day 101: bear (P=0.52) → bear ← flickering!
Day 102: bull (P=0.55) → bull ← flickering!
Day 103: bull (P=0.80) → bull
```

With gating:
```
Day 100: bull (P=0.74) → bull
Day 101: bear (P=0.52) → bull  (rejected: P < 0.70)
Day 102: bull (P=0.55) → bull  (no change needed)
Day 103: bull (P=0.80) → bull
```

Much more stable signal → fewer trades → lower costs.

---

## 8. Why Not Just Use Volatility Thresholds?

A common simple approach: "If VIX > 25, go defensive."  Why bother with an
HMM?

| Criteria | Vol Threshold | HMM |
|---|---|---|
| Number of features | 1 (volatility only) | Many (return, vol, momentum, correlation, credit, ...) |
| Threshold choice | Manual / arbitrary | Learned from data |
| Transition logic | Instantaneous | Probabilistic with persistence |
| Captures vol regimes *within* bull markets | No — triggers false alarm | Yes — uses vol *trend* + return to distinguish |
| Adapts to structural changes | No — fixed threshold | Partially — emission distributions are learned |
| Calibration | Backtested guess | Maximum likelihood (Baum-Welch) |

The HMM's key advantage is **multivariate pattern recognition**: it considers
the *joint* behaviour of multiple features rather than a single threshold.
A day with high volatility + positive returns + falling vol trend +
negative equity-bond correlation is very different from a day with high
volatility + negative returns + rising vol trend + positive equity-bond
correlation — but a VIX threshold treats them identically.

---

## 9. Practical Pitfalls

### 9.1 Number of States

More states ≠ better.  With too many:
- States become poorly separated (overlapping Gaussians).
- The model "flickers" between similar states.
- You need more data to reliably estimate more parameters.

**Rule of thumb:** Start with 2 or 3 states.  Use model selection criteria
(BIC/AIC or cross-validated log-likelihood) to justify adding more.  KEL
defaults to 3.

### 9.2 Feature Scale Domination

If one feature has values in the range [0, 0.001] (daily returns) and another
in [0, 30] (VIX level), the Gaussian emission distributions will be
dominated by the high-variance feature.  The model effectively ignores the
small-scaled feature.

**Fix:** Z-score all features (KEL does this at two levels: rolling z-score
in the feature builder, and a global z-score inside the HMM detector).

### 9.3 Non-Stationarity

HMMs assume the transition and emission parameters are constant over time.
Markets are not truly stationary — the "bull" of 2010–2020 may have different
statistical characteristics from the "bull" of the 2000s.

**Mitigations:**
- Rolling z-scores adapt the feature scale over time.
- Walk-forward refitting (periodically re-train on a rolling window).
- Use features that are inherently more stationary (ratios, z-scores,
  correlations) rather than raw levels.

### 9.4 Covariance Type

The emission covariance can be:

| Type | Parameters per State | When to Use |
|---|---|---|
| `"full"` | $d(d+1)/2$ | Large datasets, few features |
| `"diag"` | $d$ | Default — robust, assumes feature independence within state |
| `"spherical"` | $1$ | Very few data points |
| `"tied"` | $d(d+1)/2$ shared | All states have same covariance, only means differ |

With 7 features and ~4,600 observations, `"full"` estimates 28 parameters
per state — which can become numerically ill-conditioned.  KEL uses `"diag"`.

### 9.5 EM Local Optima

The Baum-Welch (EM) algorithm finds a *local* maximum, not necessarily the
global one.  Different random seeds can produce different solutions.

**Mitigations:**
- Fix `random_state` for reproducibility.
- Run multiple seeds and pick the model with highest log-likelihood.
- Sanity-check that regime labels make economic sense.

### 9.6 Look-Ahead Bias

If you fit the HMM on the full sample and then "predict" regimes on the same
data, you are using future information to determine past regimes.  This
inflates backtest performance.

**Fix:** Expanding-window or walk-forward fitting — at each point in time,
only use data up to that point to fit the model.  KEL's current implementation
uses full-sample fit (noted as a known limitation in `v2_technical_notes.md`).

---

## 10. How KEL Implements It

### 10.1 Architecture Overview

```
┌─────────────────────┐
│   Daily ETF Prices  │
│  (SPY, TLT, HYG..)  │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Feature Builder     │  ← kel.regimes.features.build_regime_features()
│  • return, vol       │
│  • vol_trend         │     7 features, rolling z-scored
│  • momentum          │
│  • equity-bond corr  │
│  • credit spread     │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  HMM Detector        │  ← kel.regimes.hmm.HMMRegimeDetector
│  • Internal z-score  │
│  • Fit: Baum-Welch   │     3 states, diag covariance
│  • Predict: gated    │     P(new) > 0.70 + 5-day hold
│    posterior decode   │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Regime Series       │
│  [bear, bull, bull,  │     Daily regime labels
│   neutral, neutral..]│
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Regime Allocator    │  ← kel.strategy.allocation.RegimeAllocator
│  bear → defensive   │
│  neutral → balanced  │     Maps each day's regime to ETF weights
│  bull → risk-on      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Backtester          │  ← kel.strategy.backtest.Backtester
│  Weighted returns    │
│  − transaction costs │     Monthly rebalancing, 10 bps costs
│  = portfolio equity  │
└─────────────────────┘
```

### 10.2 Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Number of states | 3 | Avoids overfitting; matches intuitive bear/neutral/bull framework |
| Covariance type | `"diag"` | Prevents ill-conditioned matrices with 7 features |
| Feature normalisation | Two-stage (rolling z-score + internal z-score) | Ensures scale-invariance at both the feature-engineering and model levels |
| Prediction method | Posterior probability with gating | Reduces flickering and turnover vs. raw Viterbi decode |
| Confidence threshold | 0.70 | Balances responsiveness with stability |
| Min hold period | 5 days | Acts as a debounce filter to prevent whipsaw |

### 10.3 What the HMM Learns from SPY Data

The model discovers three distinct Gaussian clusters in the 7-dimensional
feature space:

- **Bear:** Negative short-return z-score, high and rising volatility
  z-score, negative momentum, positive equity-bond correlation (both
  stocks and bonds falling together), widening credit spread.
- **Neutral:** Near-zero everything — a "normal" market with no strong
  directional signals.
- **Bull:** Positive return z-score, moderate or falling volatility,
  positive momentum, negative equity-bond correlation (the traditional
  diversification benefit is working), tight credit spreads.

The transition matrix confirms economic intuition: direct bear ↔ bull
transitions are rare (~0.2%); the market almost always passes through
neutral as an intermediate state.

---

## 11. Glossary

| Term | Definition |
|---|---|
| **Markov property** | The next state depends only on the current state, not the history |
| **Hidden state** | An unobservable variable that influences what we measure (the "regime") |
| **Emission** | The observable measurement generated by a hidden state (returns, vol, etc.) |
| **Transition matrix** ($A$) | Matrix of probabilities for switching between hidden states |
| **Emission distribution** ($B$) | Probability distribution of observations given each state |
| **Initial distribution** ($\pi$) | Probability of starting in each state |
| **Gaussian HMM** | An HMM where emissions follow a multivariate normal distribution |
| **Baum-Welch** | EM algorithm for learning HMM parameters from data (unsupervised) |
| **Viterbi algorithm** | Finds the single most likely hidden-state sequence given observations |
| **Forward-Backward** | Computes marginal posterior probabilities of each state at each time |
| **Posterior probability** | $P(\text{state}_t = i \,|\, \text{all observations})$ — how confident we are in state $i$ at time $t$ |
| **Regime** | A market "state" characterised by distinct return/vol/correlation patterns |
| **Covariance type** | Controls complexity of the emission Gaussian: full, diag, spherical, tied |
| **BIC/AIC** | Information criteria for model selection (penalise complexity) |
| **Z-score** | $(x - \mu) / \sigma$ — centres and scales a variable to unit variance |
| **Probability gating** | Only change regime when posterior confidence exceeds a threshold |
| **Persistence filter** | Minimum holding period before allowing a regime switch |

---

## 12. Further Reading

### Textbooks
- Rabiner, L.R. (1989). *A Tutorial on Hidden Markov Models and Selected
  Applications in Speech Recognition.* Proceedings of the IEEE, 77(2).
  — The classic HMM tutorial. Dense but comprehensive.
- Bishop, C.M. (2006). *Pattern Recognition and Machine Learning*, Chapter 13.
  — Modern treatment with clear graphical-model perspective.
- Murphy, K.P. (2012). *Machine Learning: A Probabilistic Perspective*,
  Chapter 17. — Excellent coverage of HMMs in the ML context.

### Finance-Specific
- Hamilton, J.D. (1989). *A New Approach to the Economic Analysis of
  Nonstationary Time Series and the Business Cycle.* Econometrica.
  — The foundational paper on Markov-switching models in economics.
- Bulla, J. & Bulla, I. (2006). *Stylized facts of financial time series
  and hidden semi-Markov models.* Computational Statistics & Data Analysis.
- Nystrup, P. et al. (2017). *Long Memory of Financial Time Series and
  Hidden Markov Models with Time-Varying Parameters.* Journal of Forecasting.

### Software
- `hmmlearn` — Python library used by KEL.
  [hmmlearn.readthedocs.io](https://hmmlearn.readthedocs.io/)
- `statsmodels.tsa.regime_switching` — Alternative Markov-switching regression
  implementation in Python.
