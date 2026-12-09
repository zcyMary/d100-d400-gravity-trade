"""Test pair-year matching and descriptive group contrasts."""

import pandas as pd
import pytest

from gravity_trade.eda import reciprocal_trade


def test_reciprocal_trade_matches_year_and_direction() -> None:
    """Retain each matching pair-year once and drop isolated directions."""
    frame = pd.DataFrame(
        {
            "iso3_o": ["AAA", "BBB", "AAA", "CCC", "AAA"],
            "iso3_d": ["BBB", "AAA", "BBB", "AAA", "BBB"],
            "pair_id": ["AAA|BBB", "AAA|BBB", "AAA|BBB", "AAA|CCC", "AAA|BBB"],
            "year": [2020, 2020, 2019, 2020, 2020],
            "log_trade": [2.0, 6.0, 1.0, 3.0, 4.0],
        }
    )
    result = reciprocal_trade(frame)
    assert result.index.tolist() == [("AAA|BBB", 2020)]
    assert result.iloc[0].to_dict() == pytest.approx({"a_to_b": 3.0, "b_to_a": 6.0})


def test_rta_blank_with_agreement_is_distinct() -> None:
    """Use the WTO indicator to distinguish two meanings of a blank type."""
    from gravity_trade.eda import category_effects

    frame = pd.DataFrame(
        {
            "contig": [0, 0, 1],
            "col45": [1, 0, 0],
            "comrelig": [0, 0.5, 1],
            "sibling_ever": [0, 1, 1],
            "comleg_posttrans": [0, 1, 0],
            "comlang_off": [0, 1, 1],
            "fta_wto": [0, 1, 1],
            "rta_type": ["none", "none", "4.0"],
            "log_trade": [2.0, 4.0, 6.0],
        }
    )
    binary, rta = category_effects(frame)
    assert binary.contrast.is_monotonic_increasing
    assert "comrelig" not in set(binary.feature)
    assert {"col45", "sibling_ever", "comleg_posttrans"} <= set(binary.feature)
    assert rta.at["No agreement", "size"] == 1
    assert rta.at["Agreement type unrecorded", "contrast"] == 2
    assert rta.at["Free trade agreement", "contrast"] == 4
