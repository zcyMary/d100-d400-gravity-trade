"""Test the cleaning contract on a two-country panel."""

import math

import pandas as pd
import pytest

from gravity_trade.data import COLUMNS
from gravity_trade.preprocessing import FEATURES, clean


def test_exact_lags_and_symmetric_group() -> None:
    """Exclude missing calendar lags and group both directions together."""
    rows = []
    for year in (1995, 1996, 1998):
        for origin, dest in (("AAA", "BBB"), ("BBB", "AAA")):
            row = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=origin,
                iso3_d=dest,
                country_id_o=origin,
                country_id_d=dest,
                tradeflow_baci=year,
                gdp_o=year,
                gdp_d=year,
            )
            rows.append(row)
    data, audit = clean(pd.DataFrame(rows))
    assert audit["positive_baci"] == 4
    assert len(data) == 2
    assert data.pair_id.unique().tolist() == ["AAA|BBB"]
    assert data.log_gdp_o_lag.apply(math.exp).tolist() == pytest.approx([1995, 1995])
    assert "tradeflow_baci" not in FEATURES
