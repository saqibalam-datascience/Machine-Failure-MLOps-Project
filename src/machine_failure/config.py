"""Configuration loading and path resolution helpers."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def resolve_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    target = Path(path)
    return target if target.is_absolute() else PROJECT_ROOT / target


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration from disk into a dictionary."""
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must parse to a YAML mapping: {resolved}")

    return config


def get_feature_lists(config: dict[str, Any] | None = None) -> tuple[list[str], list[str]]:
    """Return (categorical_cols, numeric_cols) cleanly even if a YAML list is empty."""
    cfg = config or load_config()
    features = cfg.get("features") or {}
    cat_cols = list(features.get("categorical_cols") or [])
    num_cols = list(features.get("numeric_cols") or [])
    return cat_cols, num_cols
