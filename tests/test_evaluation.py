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


def test_ale_centers_on_occupied_bins() -> None:
    """Handle ties and gaps without misaligning local effect coordinates."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    from gravity_trade.evaluation import accumulated_local_effects

    sample = pd.DataFrame(
        {"remoteness_o": np.repeat([1.0, 2.0, 4.0, 8.0], [8, 5, 4, 8])}
    )
    model = Pipeline([("linear", LinearRegression())]).fit(
        sample, 2 * sample.remoteness_o
    )
    output = accumulated_local_effects(sample, {"linear": model}, "remoteness_o")
    assert len(output) > 1
    assert output.effect.is_monotonic_increasing
    sample["remoteness_o"] = 1
    assert accumulated_local_effects(sample, {"linear": model}, "remoteness_o").empty
