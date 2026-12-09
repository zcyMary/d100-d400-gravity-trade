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


def test_normalized_gini_oracle_random_and_reversed() -> None:
    """Check the oracle, all-tied random expectation, and reversed ranking."""
    from gravity_trade.evaluation import normalized_gini

    amounts = np.array([1.0, 2.0, 10.0, 20.0])
    assert normalized_gini(amounts, amounts) == pytest.approx(1)
    assert normalized_gini(amounts, np.ones(len(amounts))) == pytest.approx(0)
    assert normalized_gini(amounts, -amounts) == pytest.approx(-1)


def test_dalex_matches_handwritten_lightgbm_pdp() -> None:
    """Verify the same predictions, rows, and grid using both PDP implementations."""
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.pipeline import Pipeline

    from gravity_trade.model_checks import validate_dalex_pdp

    values = pd.DataFrame({"log_dist": np.linspace(1, 7, 100)})
    response = np.cos(values.log_dist)
    model = Pipeline(
        [("trees", LGBMRegressor(n_estimators=12, verbosity=-1, n_jobs=1))]
    )
    model.fit(values, response)
    checked = validate_dalex_pdp(model, values.assign(log_trade=response))
    assert len(checked) == 16
    assert checked.absolute_difference.max() < 1e-9


def test_stopping_point_detects_late_improvement() -> None:
    """Check that the traced path can improve after a larger delta's stop."""
    from gravity_trade.model_checks import stopping_point

    losses = np.array([1.0, 0.999, 0.998, 0.997, 0.996, 0.995])
    assert stopping_point(losses, 2, 0.002) == (1, 3)
    assert stopping_point(losses, 2, 0) == (6, 6)
