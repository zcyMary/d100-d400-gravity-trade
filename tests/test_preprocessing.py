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


def test_prepared_data_respects_validation_contract() -> None:
    """Validate clean outputs and fail on a deliberately missing target."""
    from gravity_trade.model_training import split_pairs
    from gravity_trade.preprocessing import validate_prepared

    rows = []
    for year in (1995, 1996, 2020, 2021):
        for origin, destination in (
            ("AAA", "BBB"),
            ("BBB", "AAA"),
            ("AAA", "CCC"),
            ("CCC", "AAA"),
            ("AAA", "AAA"),
        ):
            row = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=origin,
                iso3_d=destination,
                country_id_o=origin,
                country_id_d=destination,
                tradeflow_baci=20.0,
            )
            rows.append(row)
    data, _ = clean(pd.DataFrame(rows))
    validate_prepared(data)
    assert data.year.between(1996, 2020).all()
    assert data.log_trade.notna().all()
    assert data.iso3_o.ne(data.iso3_d).all()
    train, holdout = split_pairs(data)
    assert set(train.pair_id).isdisjoint(holdout.pair_id)
    with pytest.raises(ValueError, match="finite trade"):
        validate_prepared(data.assign(log_trade=float("nan")))
