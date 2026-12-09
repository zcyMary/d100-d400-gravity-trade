"""Exercise grouped splitting, Gaussian parameter routing, and scoring."""

import ast
from pathlib import Path

import numpy as np
import optuna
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
        estimator_grid(),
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
    extended = pd.concat(
        [rows.sample(frac=1, random_state=43), pd.DataFrame({"pair_id": [810]})]
    )
    later_train, later_test = split_pairs(extended)
    assert set(train.pair_id) == set(later_train.pair_id) & set(rows.pair_id)
    assert set(test.pair_id) == set(later_test.pair_id) & set(rows.pair_id)


@pytest.mark.parametrize("feature", ["tradeflow_baci", "iso3_o", "tradeflow_imf_o"])
def test_reject_leaking_feature(feature: str) -> None:
    """Disallow trade data or country ID as direct model inputs."""
    with pytest.raises(ValueError, match=feature):
        validate_features([*CORE, feature])


@pytest.mark.parametrize("name", ["GLM", "GLM-linear"])
def test_gaussian_country_effects_ignore_unseen_countries(name: str) -> None:
    """Fit role-specific country indicators and predict on unseen countries."""
    data = pd.DataFrame(
        {
            "iso3_o": ["AAA", "AAA", "BBB", "BBB"],
            "iso3_d": ["CCC", "DDD", "CCC", "DDD"],
        }
    )
    model = pipeline(name, ["iso3_o", "iso3_d"], alpha=0.001).fit(
        data, np.array([1.0, 2.0, 3.0, 4.0])
    )
    encoder = model.named_steps["features"].named_transformers_["category"]
    unknown = pd.DataFrame({"iso3_o": ["XXX"], "iso3_d": ["YYY"]})
    assert encoder.transform(unknown).nnz == 0
    assert np.isfinite(model.predict(unknown)).all()
    with pytest.raises(ValueError, match="pair_id"):
        pipeline(name, ["iso3_o", "pair_id"])


def test_lightgbm_cannot_include_country_codes() -> None:
    """Keep direct country identifiers out of the tree feature allowlist."""
    with pytest.raises(ValueError, match="iso3_o"):
        pipeline("LGBM", ["iso3_o"])


def test_score() -> None:
    """Check signed bias and losses against a hand-calculated case."""
    result = score(pd.Series([1.0, 3.0]), np.array([2.0, 3.0]))
    assert result == pytest.approx(
        {"r2": 0.5, "mse": 0.5, "rmse": np.sqrt(0.5), "mae": 0.5, "bias": 0.5}
    )


def test_tree_search_uses_grouped_early_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare grouped Optuna searches at two fixed LightGBM budgets."""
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
    monkeypatch.setitem(CONFIG["lgbm"], "trials", 3)
    monkeypatch.setitem(CONFIG, "tuning_fraction", 1)
    monkeypatch.setitem(CONFIG["lgbm"], "max_estimators", 10)
    monkeypatch.setitem(CONFIG["lgbm"], "stopping_rounds", 2)
    monkeypatch.setitem(CONFIG["lgbm"], "threads", 1)
    out = tmp_path / "cv.csv"
    model, result = tune("LGBM", data, out)
    details = pd.read_csv(out)
    assert 1 <= result["parameters"]["n_estimators"] <= 10
    assert len(details) == 3
    assert details.state.eq("COMPLETE").all()
    assert result["attempted_trials"] == 3
    assert max(result["early_stopping_fold_iterations"]) <= 10
    assert model.predict(data).shape == (n,)

    monkeypatch.setitem(CONFIG["lgbm"], "threads", 4)
    repeat_path = tmp_path / "cv-four-threads.csv"
    repeated_model, repeated_result = tune("LGBM", data, repeat_path)
    assert repeated_result == result
    # A tied loss can shift the best round of a non-winning constant fit.
    repeat_details = pd.read_csv(repeat_path)
    fold_fields = ["user_attrs_fold_iterations", "user_attrs_fold_mse"]
    pd.testing.assert_frame_equal(
        repeat_details.drop(columns=fold_fields),
        details.drop(columns=fold_fields),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(repeated_model.predict(data), model.predict(data))

    def prune_second_trial(trial: optuna.Trial) -> bool:
        return trial.number == 1

    monkeypatch.setattr(optuna.Trial, "should_prune", prune_second_trial)
    pruned_path = tmp_path / "cv-pruned.csv"
    tune("LGBM", data, pruned_path)
    trial_rows = pd.read_csv(pruned_path)
    assert trial_rows.state.to_list() == ["COMPLETE", "PRUNED", "COMPLETE"]
    assert trial_rows.user_attrs_fold_mse.map(
        lambda value: len(ast.literal_eval(value))
    ).to_list() == [3, 1, 3]
    pruned = trial_rows.iloc[1]
    assert pruned.value == ast.literal_eval(pruned.user_attrs_fold_mse)[0]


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
