"""Configuration, project root resolution, and offline environment helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return the CampusLens project root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root if not already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (get_project_root() / p).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config/defaults.json (or a custom config file)."""
    path = resolve_project_path(config_path or "config/defaults.json")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def enforce_offline_env() -> None:
    """Set environment variables to enforce offline HuggingFace and telemetry-off behavior."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
