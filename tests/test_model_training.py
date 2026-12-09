"""Exercise grouped splitting, Gaussian parameter routing, and scoring."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from glum import GeneralizedLinearRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold

from gravity_trade.evaluation import score
from gravity_trade.model_training import split_pairs
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import CORE, validate_features
from gravity_trade.tuning import estimator_grid


def test_glm_grid() -> None:
    """Route the configured alpha grid to the course GLM estimator."""
    rng = np.random.default_rng(42)
    inputs = pd.DataFrame(rng.normal(size=(240, 3)), columns=CORE)
    groups = np.repeat(np.arange(60), 4)
    outcome = inputs.iloc[:, 0] + inputs.iloc[:, 1] - inputs.iloc[:, 2]
    search = GridSearchCV(
        pipeline("GLM", CORE),
        estimator_grid("GLM"),
        cv=GroupKFold(3),
        error_score="raise",
    ).fit(inputs, outcome, groups=groups)
    assert isinstance(search.best_estimator_[-1], GeneralizedLinearRegressor)
    assert np.isfinite(search.best_score_)


def test_group_split() -> None:
    """Keep every direction and year of each undirected key in one partition."""
    rows = pd.DataFrame({"pair_id": np.repeat(np.arange(12), 4)})
    train, test = split_pairs(rows)
    assert set(train.pair_id).isdisjoint(test.pair_id)
    assert len(test) + len(train) == len(rows)


@pytest.mark.parametrize("feature", ["tradeflow_baci", "iso3_o", "tradeflow_imf_o"])
def test_reject_leaking_feature(feature: str) -> None:
    """Disallow trade data or country ID as direct model inputs."""
    with pytest.raises(ValueError, match=feature):
        validate_features([*CORE, feature])


def test_score() -> None:
    """Check signed bias and losses against a hand-calculated case."""
    result = score(pd.Series([1.0, 3.0]), np.array([2.0, 3.0]))
    assert result == pytest.approx(
        {"r2": 0.5, "mse": 0.5, "rmse": np.sqrt(0.5), "mae": 0.5, "bias": 0.5}
    )


def test_tree_search_uses_grouped_early_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run one real tree candidate with a small grouped validation fixture."""
    from gravity_trade.config import CONFIG
    from gravity_trade.preprocessing import CATEGORICAL, FEATURES, MULTILATERAL
    from gravity_trade.tuning import tune

    rng = np.random.default_rng(843)
    n = 500
    data = pd.DataFrame(
        {name: rng.normal(size=n) for name in FEATURES if name not in MULTILATERAL}
    )
    for name in set(CATEGORICAL) & set(data):
        data[name] = np.where(np.arange(n) % 2, "1", "0")
    data["iso3_o"] = np.where(np.arange(n) % 2, "AAA", "BBB")
    data["iso3_d"] = "CCC"
    data["pair_id"] = np.repeat(np.arange(n // 5), 5)
    data["log_trade"] = data.log_gdp_o_lag - data.log_dist
    monkeypatch.setitem(CONFIG["lgbm"], "trials", 1)
    monkeypatch.setitem(CONFIG, "tuning_fraction", 1)
    monkeypatch.setitem(CONFIG["lgbm"], "max_estimators", 10)
    monkeypatch.setitem(CONFIG["lgbm"], "extended_estimators", 10)
    monkeypatch.setitem(CONFIG["lgbm"], "stopping_rounds", 2)
    monkeypatch.setitem(CONFIG["lgbm"], "threads", 1)
    out = tmp_path / "cv.csv"
    model, result = tune("LGBM", data, out)
    details = pd.read_csv(out).iloc[0]
    assert 1 <= result["parameters"]["n_estimators"] <= 10
    assert details.fold_1_best_iteration <= 10
    assert model.predict(data).shape == (n,)


def test_screening_promotes_low_rate_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain the best slow candidate even when two fast trials screen better."""
    from gravity_trade import tuning
    from gravity_trade.config import CONFIG

    settings = CONFIG["lgbm"]
    monkeypatch.setitem(settings, "finalists", 2)
    monkeypatch.setitem(settings, "low_rate_finalists", 1)
    calls: list[tuple[float, int]] = []

    def score_only(base: object, folds: object, params: dict[str, float], limit: int):
        rate = params["learning_rate"]
        calls.append((rate, limit))
        return [1 - rate], [limit]

    monkeypatch.setattr(tuning, "tree_trial", score_only)
    fold = (
        None,
        pd.Series(dtype=float),
        None,
        pd.Series(dtype=float),
        None,
        pd.Series(dtype=float),
    )
    records = [
        {"trial": i, "learning_rate": rate}
        for i, rate in enumerate((0.02, 0.025, 0.07, 0.12), start=1)
    ]
    promoted = tuning.screen_trials(
        pipeline("LGBM", CORE), fold, records, ["learning_rate"], tmp_path / "cv.csv"
    )
    assert [row["trial"] for row in promoted] == [2, 4]
    assert len(calls) == 4
    assert dict(calls)[0.02] > dict(calls)[0.12]


def test_tuning_sample_keeps_complete_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select an exact pair share and preserve every record of each sampled pair."""
    from gravity_trade.config import CONFIG
    from gravity_trade.tuning import tuning_sample

    data = pd.DataFrame({"pair_id": np.repeat(np.arange(20), np.arange(1, 21))})
    monkeypatch.setitem(CONFIG, "tuning_fraction", 0.4)
    selected = tuning_sample(data)
    assert selected.pair_id.nunique() == 8
    assert selected.equals(data.loc[data.pair_id.isin(selected.pair_id)])
    assert selected.equals(tuning_sample(data))


def test_temporal_sensitivity_refits_without_tuning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse primary settings and send only pre-cutoff rows to the temporal fit."""
    from gravity_trade import model_training

    frame = pd.DataFrame(
        {
            "year": [2015] * 10 + [2016] * 10,
            "log_trade": np.arange(20, dtype=float),
        }
    )
    fits: list[tuple[str, int, object]] = []

    class FixedModel:
        def __init__(self, name: str, alpha: object) -> None:
            self.name = name
            self.alpha = alpha

        def fit(self, x: pd.DataFrame, y: pd.Series):
            fits.append((self.name, int(x.year.max()), self.alpha))
            return self

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(x))

    def pipeline_stub(name: str, features: list[str], **params: object) -> FixedModel:
        return FixedModel(name, params["alpha"])

    def reject_tuning(*args: object) -> None:
        raise AssertionError("Sensitivity checks must not tune hyperparameters")

    monkeypatch.setattr(model_training, "pipeline", pipeline_stub)
    monkeypatch.setattr(model_training, "tune", reject_tuning)
    chosen = {
        "GLM": {"parameters": {"alpha": 0.1}},
        "LGBM": {"parameters": {"alpha": 0.2}},
    }
    result = model_training.split_sensitivity(
        frame, frame.iloc[::2], frame.iloc[1::2], chosen
    )
    assert len(result) == 4
    assert fits[::2] == [("GLM", 2015, 0.1), ("LGBM", 2015, 0.2)]
