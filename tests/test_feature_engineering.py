"""Verify fold-specific remoteness and sklearn transformer behavior."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from gravity_trade.feature_engineering import RemotenessTransformer


@pytest.fixture
def links() -> pd.DataFrame:
    """Create links whose partner GDPs are 1 and 3."""
    return pd.DataFrame(
        {
            "iso3_o": ["AAA", "AAA"],
            "iso3_d": ["BBB", "CCC"],
            "year": [2020, 2020],
            "log_dist": [2.0, 4.0],
            "log_gdp_o_lag": [0.0, 0.0],
            "log_gdp_d_lag": [0.0, np.log(3)],
        }
    )


@pytest.mark.parametrize(
    ("country", "expected"), [("AAA", 3.5), ("BBB", 2), ("CCC", 4), ("ZZZ", 3.5)]
)
def test_mapping(links: pd.DataFrame, country: str, expected: float) -> None:
    """Check weighted averages, column order and the unseen-country fallback."""
    transformer = RemotenessTransformer().fit(links)
    result = transformer.transform(links.iloc[:, ::-1].assign(iso3_o=country))
    assert len(result) == len(links)
    assert result.remoteness_o.to_numpy() == pytest.approx([expected] * len(links))


def test_train_only(links: pd.DataFrame) -> None:
    """Changing prediction rows leaves the training mapping intact."""
    transformer = RemotenessTransformer().fit(links)
    shifted = links.assign(log_dist=links.log_dist + 1)
    assert transformer.transform(shifted).remoteness_o.iloc[0] == pytest.approx(3.5)
    assert transformer.fit(shifted).transform(links).remoteness_o.iloc[
        0
    ] == pytest.approx(4.5)


def test_requires_fit(links: pd.DataFrame) -> None:
    """Reject calls before fit."""
    with pytest.raises(NotFittedError):
        RemotenessTransformer().transform(links)
