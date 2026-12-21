"""Load YAML configuration from ``configs/``."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@cache
def load(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` (cached)."""
    path = CONFIG_DIR / f"{name}.yaml"
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping, got {type(data).__name__}")
    return data


def data_dir() -> Path:
    """Root data directory (``data/`` by default, overridable with ``F1EL_DATA_DIR``)."""
    env = os.environ.get("F1EL_DATA_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / load("data")["paths"]["data_dir"]
