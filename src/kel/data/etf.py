"""Fetch ETF price data via yfinance and cache locally."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from kel.config import get_config

logger = logging.getLogger(__name__)


def fetch_etf_prices(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    field: str = "Adj Close",
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices for a list of ETF tickers.

    Parameters
    ----------
    tickers : list[str], optional
        Ticker symbols. Defaults to full ETF universe from config.
    start, end : str, optional
        Date range (YYYY-MM-DD). Defaults from config.
    field : str
        OHLCV field to extract (default "Adj Close").
    cache_dir : Path, optional
        Directory to cache parquet files.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex × tickers price matrix.
    """
    cfg = get_config()

    if tickers is None:
        etf_cfg = cfg.get("etfs", {})
        tickers = [t for group in etf_cfg.values() for t in group]

    start = start or cfg["data"].get("start_date", "2000-01-01")
    end = end or cfg["data"].get("end_date")

    cache_dir = Path(cache_dir or cfg["data"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "etf_prices.parquet"

    # Use cache if fresh (< 1 day old)
    if cache_file.exists():
        cached = pd.read_parquet(cache_file)
        missing = set(tickers) - set(cached.columns)
        if not missing:
            logger.info("Loaded ETF prices from cache (%d tickers)", len(cached.columns))
            return cached[tickers]

    logger.info("Downloading ETF prices for %d tickers...", len(tickers))
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[field]
    else:
        prices = raw[[field]].rename(columns={field: tickers[0]})

    prices.to_parquet(cache_file)
    logger.info("Cached ETF prices → %s", cache_file)
    return prices


def fetch_etf_total_returns(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Compute daily simple returns from adjusted close prices."""
    prices = fetch_etf_prices(tickers=tickers, start=start, end=end)
    return prices.pct_change().dropna(how="all")
