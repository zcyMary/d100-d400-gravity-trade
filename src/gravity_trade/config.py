"""Read project-wide experiment settings from YAML."""

from pathlib import Path
from typing import Any

import yaml

from gravity_trade.paths import ROOT


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Read the settings mapping from path and reject a non-mapping document."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise TypeError(f"Expected a configuration mapping in {path}")
    return settings


CONFIG = load_config()
SEED: int = CONFIG["seed"]
