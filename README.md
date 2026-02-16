# KEL — Economic Regime, Cycle & ETF Research

Research toolkit for analysing economic regimes, business cycles, and constructing long-term ETF investment strategies.

## Project Structure

```
kel/
├── config/
│   └── settings.yaml          # ETF universe, FRED series, model parameters
├── data/
│   ├── raw/                   # Cached raw downloads (git-ignored)
│   ├── processed/             # Transformed datasets (git-ignored)
│   └── external/              # Manual / third-party data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_regime_detection.ipynb
│   ├── 03_cycle_analysis.ipynb
│   └── 04_strategy_backtest.ipynb
├── outputs/
│   ├── figures/               # Saved charts
│   └── reports/               # Generated reports
├── src/kel/                   # Installable Python package
│   ├── data/                  # Data ingestion & processing
│   │   ├── etf.py             #   ETF price fetcher (yfinance)
│   │   ├── macro.py           #   Macro indicator fetcher (FRED)
│   │   └── processing.py      #   Transforms, alignment, features
│   ├── regimes/               # Regime detection
│   │   ├── hmm.py             #   Hidden Markov Model detector
│   │   ├── rules.py           #   Rule-based (growth × inflation)
│   │   └── visualization.py   #   Regime overlay plots
│   ├── cycles/                # Business cycle analysis
│   │   ├── dating.py          #   Peak/trough detection, yield curve
│   │   └── indicators.py      #   Diffusion index, leading indicators
│   ├── strategy/              # Portfolio construction & backtesting
│   │   ├── allocation.py      #   Regime → ETF weight mapping
│   │   ├── backtest.py        #   Vectorized backtester
│   │   └── analytics.py       #   Performance metrics & reporting
│   └── config.py              # YAML config loader
├── tests/                     # pytest test suite
├── pyproject.toml             # Build config & dependencies
└── .gitignore
```

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 2. Install in editable mode with dev tools
pip install -e ".[dev]"

# 3. Set FRED API key (get one at https://fred.stlouisfed.org/docs/api/api_key.html)
set FRED_API_KEY=your_key_here          # Windows
# export FRED_API_KEY=your_key_here     # Linux/Mac

# 4. Run tests
pytest

# 5. Launch notebooks
jupyter lab notebooks/
```

## Research Modules

### Data (`kel.data`)
- **ETF prices** via `yfinance` with local parquet caching
- **Macro indicators** from FRED (GDP, CPI, yield curve, etc.)
- **Processing** — resampling, rolling returns/vol, z-scores, alignment

### Regime Detection (`kel.regimes`)
- **HMM** — Gaussian Hidden Markov Model (2–6 states, default **3**: bear / neutral / bull)
  - Diagonal covariance with internal z-scoring for stability
  - **Probability gating** — regime only changes when P(new) > 70%
  - **Persistence filter** — minimum 5-day hold to prevent flickering
- **Feature builder** (`kel.regimes.features`) — enriched feature set:
  - Price-based: rolling return, volatility, vol trend (short/long ratio), momentum, return/vol ratio
  - Cross-asset: equity-bond correlation (detects rate-driven selloffs), credit spread proxy (HYG−IEF)
  - Macro: yield curve spread (T10Y2Y) when FRED data available
  - All features rolling z-scored to prevent raw-volatility domination
- **Rule-based** — Growth × Inflation quadrant model (Goldilocks / Reflation / Stagflation / Contraction)
- Regime probability time-series and overlay visualisations

### Cycle Analysis (`kel.cycles`)
- **Turning-point detection** — Bry-Boschan style peak/trough finder
- **Yield curve** — Slope classification, recession probability (Estrella-Mishkin)
- **Leading indicators** — Diffusion index, composite leading index, cycle clock

### Strategy (`kel.strategy`)
- **Regime-conditional allocation** — predefined ETF weight maps per regime with configurable tilts
- **Backtester** — vectorized engine with transaction costs, rebalancing, and benchmark comparison
- **Analytics** — CAGR, Sharpe, Calmar, drawdown, monthly heatmaps, multi-panel reports

## Baseline Strategy & Performance

### v1 Baseline (4-state HMM, return + vol only)

The original strategy used a 4-state HMM fitted on just two features (21-day return and volatility). It suffered from the **"Low-Volatility Trap"**: the model interpreted any uptick in vol as crisis, spending 64% of the sample in defensive regimes (crisis + contraction). Heavy TLT allocations in defensive modes also hurt during rate-driven selloffs when equity-bond correlations turned positive.

| Metric | v1 Strategy |
|---|---|
| CAGR | 3.93% |
| Sharpe | 0.35 |
| Max Drawdown | −40.1% |
| Calmar | 0.10 |
| Info Ratio | −0.55 |

### v2 Improved (3-state HMM, enriched features, probability gating)

Key improvements based on quantitative feedback:

| Problem | Fix | Impact |
|---|---|---|
| Vol ≠ crisis ("Low-Vol Trap") | Expanded features: vol *trend*, momentum, return/vol ratio, equity-bond correlation, credit spread | Distinguishes panic from volatile expansion |
| 4-state overfitting | Reduced to 3 states (bear / neutral / bull) | Eliminates "regime flickering" |
| Trading on noise | Probability threshold: only rebalance when P(new regime) > 70% | Cuts turnover dramatically |
| Whipsaw losses | Persistence filter: minimum 5-day hold before regime switch | Reduces transaction cost drag |
| TLT trap in rate selloffs | Bear allocation: TLT 25% → 5%, added DBMF 15% + DBC 10% | True non-correlation in defensive regime |

**3-regime allocation tilts:**

| Regime | Days (%) | Key Tilts |
|---|---|---|
| **Bear** | 1 175 (26%) | SHY 25%, GLD 20%, DBMF 15%, DBC 10%, BTAL 10% |
| **Neutral** | 1 676 (36%) | SPY 20%, AGG 15%, VIG 10%, GLD 10%, TIP 10% |
| **Bull** | 1 746 (38%) | SPY 30%, QQQ 15%, EFA 10%, EEM 10%, VNQ 10% |

**Results (monthly rebalancing, 10 bps costs, benchmarked vs SPY):**

| Metric | v1 | v2 | Change |
|---|---|---|---|
| Total Return | 255.5% | 427.5% | +172pp |
| CAGR | 3.93% | 9.54% | +5.61pp |
| Annualised Vol | 11.12% | 9.26% | −1.86pp |
| Sharpe Ratio | 0.35 | **1.03** | +0.68 |
| Max Drawdown | −40.1% | **−19.3%** | +20.8pp |
| Calmar Ratio | 0.10 | **0.49** | +0.39 |
| Benchmark CAGR | 10.64% | 10.69% | — |
| Excess CAGR | −6.71% | −1.15% | +5.56pp |
| Info Ratio | −0.55 | −0.15 | +0.40 |

> The strategy now captures most of SPY's return (9.54% vs 10.69%) with half the drawdown (−19.3% vs SPY's ~−34%) and meaningfully lower volatility (9.26% vs ~15%). The Calmar ratio improved from 0.10 to 0.49, approaching the 0.50 viability threshold. Remaining excess return gap is the expected cost of downside protection.

## ETF Universe

| Category | Tickers |
|---|---|
| US Equity | SPY, QQQ, IWM, VTV, VUG, VIG |
| International | EFA, EEM, VWO |
| Fixed Income | AGG, TLT, IEF, SHY, TIP, LQD, HYG |
| Real Assets | GLD, SLV, DBC, VNQ |
| Alternatives | BTAL, DBMF |

## Configuration

All parameters are centralised in [`config/settings.yaml`](config/settings.yaml):
- ETF tickers & groupings
- FRED macro series IDs
- HMM hyperparameters
- Cycle detection thresholds
- Backtest settings (rebalance frequency, costs, benchmark)

## License

MIT
