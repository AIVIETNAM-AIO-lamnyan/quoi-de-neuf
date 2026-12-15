from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "CONFIG.toml"


def resolve_config_path(path: str | Path | None = None) -> Path:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    return config_path.resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = resolve_config_path(path)
    with config_path.open("rb") as f:
        return tomllib.load(f)


def resolve_path(path: str | Path) -> Path:
    """Resolve a config or CLI path relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
