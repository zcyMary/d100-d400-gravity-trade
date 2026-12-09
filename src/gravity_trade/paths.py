"""Locate the source checkout and its generated files."""

import os
from pathlib import Path


def project_root() -> Path:
    """Return the checkout root, using GRAVITY_PROJECT_ROOT if explicitly set.

    Installed wheels can point at a checkout through the environment variable.
    The editable install resolves through the package location from any cwd.

    Args:
        None.

    Returns:
        Absolute checkout directory containing config.yaml and pixi.toml.
    """
    override = os.getenv("GRAVITY_PROJECT_ROOT")
    locations = (
        [Path(override).expanduser().resolve()]
        if override
        else [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
    )
    for location in locations:
        if (location / "config.yaml").is_file() and (location / "pixi.toml").is_file():
            return location
    raise FileNotFoundError("Gravity project root not found. Set GRAVITY_PROJECT_ROOT.")


ROOT = project_root()
DATA = ROOT / "data"
RAW = DATA / "raw"
PREPARED = DATA / "gravity.parquet"
RESULTS = ROOT / "results"
