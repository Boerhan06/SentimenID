"""Configuration loading utilities for SentimenID."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root if not absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
