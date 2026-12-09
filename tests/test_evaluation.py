"""Check grouped calibration behavior at tied predictions."""

import numpy as np
import pytest

from gravity_trade.evaluation import calibration_table


def test_constant_predictions() -> None:
    """Keep a single calibration bin for constant predictions."""
    result = calibration_table(np.array([1.0, 3.0]), np.array([4.0, 4.0]))
    assert result.iloc[0].to_dict() == pytest.approx({"actual": 2.0, "prediction": 4.0})


def test_calibration_uses_predicted_quantile_order() -> None:
    """Preserve observation/prediction alignment while grouping unsorted rows."""
    predicted = np.arange(20.0)[::-1]
    actual = 2 * predicted + 1
    result = calibration_table(actual, predicted)
    assert len(result) == 20
    assert result.actual.to_list() == list(2 * np.arange(20.0) + 1)
