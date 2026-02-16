"""Configuration loader – reads config/settings.yaml and env vars."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]  # repo root
_DEFAULT_CONFIG = _ROOT / "config" / "settings.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration, with environment variable overrides."""
    path = Path(path) if path else _DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)

    # Allow env-var override for secrets
    fred_key = os.getenv("FRED_API_KEY")
    if fred_key:
        cfg.setdefault("data", {})["fred_api_key"] = fred_key

    return cfg


# Singleton config – import and use directly
CONFIG: dict[str, Any] = {}


def get_config() -> dict[str, Any]:
    """Return cached config, loading on first call."""
    global CONFIG
    if not CONFIG:
        CONFIG = load_config()
    return CONFIG
