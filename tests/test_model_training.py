"""Exercise the nested pipeline parameter routing used by grouped CV."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, GroupKFold

from gravity_trade.model_training import estimator_grid
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import CORE


@pytest.mark.parametrize("name", ["GLM", "LGBM"])
def test_pipeline_grid(name: str) -> None:
    """Run a small cross-validation search through the real estimator pipeline."""
    rng = np.random.default_rng(42)
    inputs = pd.DataFrame(rng.normal(size=(240, 3)), columns=CORE)
    groups = np.repeat(np.arange(60), 4)
    outcome = inputs.iloc[:, 0] + inputs.iloc[:, 1] - inputs.iloc[:, 2]
    search = GridSearchCV(
        pipeline(name, CORE),
        estimator_grid(name)[:1],
        cv=GroupKFold(3),
        scoring="neg_mean_squared_error",
        error_score="raise",
    ).fit(inputs, outcome, groups=groups)
    assert np.isfinite(search.best_score_)
    assert search.predict(inputs).shape == (len(inputs),)
