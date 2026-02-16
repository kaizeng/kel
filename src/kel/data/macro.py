"""Fetch macroeconomic time-series from FRED."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from kel.config import get_config

logger = logging.getLogger(__name__)


def _get_fred_client():
    """Create a fredapi.Fred client using the configured API key."""
    from fredapi import Fred

    cfg = get_config()
    api_key = cfg["data"].get("fred_api_key")
    if not api_key:
        raise ValueError(
            "FRED API key not configured. Set FRED_API_KEY env var or config.data.fred_api_key."
        )
    return Fred(api_key=api_key)


def fetch_fred_series(
    series_ids: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Download one or more FRED series and return as a DataFrame.

    Parameters
    ----------
    series_ids : list[str], optional
        FRED series IDs. Defaults to all macro indicators from config.
    start, end : str, optional
        Date range.
    cache_dir : Path, optional
        Cache directory for parquet files.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex × series_id DataFrame.
    """
    cfg = get_config()

    if series_ids is None:
        macro_cfg = cfg.get("macro_indicators", {})
        series_ids = [s for group in macro_cfg.values() for s in group]

    start = start or cfg["data"].get("start_date", "1990-01-01")
    end = end or cfg["data"].get("end_date")

    cache_dir = Path(cache_dir or cfg["data"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "fred_macro.parquet"

    if cache_file.exists():
        cached = pd.read_parquet(cache_file)
        missing = set(series_ids) - set(cached.columns)
        if not missing:
            logger.info("Loaded FRED data from cache (%d series)", len(cached.columns))
            return cached[series_ids]

    fred = _get_fred_client()
    frames = {}
    for sid in series_ids:
        try:
            s = fred.get_series(sid, observation_start=start, observation_end=end)
            frames[sid] = s
            logger.debug("Fetched %s (%d obs)", sid, len(s))
        except Exception:
            logger.warning("Failed to fetch FRED series: %s", sid, exc_info=True)

    df = pd.DataFrame(frames)
    df.index.name = "date"
    df.to_parquet(cache_file)
    logger.info("Cached FRED data → %s", cache_file)
    return df


def fetch_macro_category(category: str, **kwargs) -> pd.DataFrame:
    """Fetch all series under a macro_indicators category (e.g., 'growth', 'inflation')."""
    cfg = get_config()
    series_ids = cfg.get("macro_indicators", {}).get(category, [])
    if not series_ids:
        raise ValueError(f"Unknown macro category: {category}")
    return fetch_fred_series(series_ids=series_ids, **kwargs)
