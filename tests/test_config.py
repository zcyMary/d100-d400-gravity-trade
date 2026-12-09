"""Validate the course-style Pydantic settings boundary."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gravity_trade.config import CONFIG, load_config


@pytest.mark.parametrize(
    ("key", "value"), [("trials", "20"), ("typo", 20), ("threads", 0), ("threads", -1)]
)
def test_config_rejects_invalid_tree_settings(
    tmp_path: Path, key: str, value: object
) -> None:
    """Reject a quoted trial count, invalid thread budget, and misspelled key."""
    settings = {**CONFIG, "lgbm": {**CONFIG["lgbm"], key: value}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValidationError, match=key):
        load_config(path)
