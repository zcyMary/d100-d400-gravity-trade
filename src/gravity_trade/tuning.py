"""Select model settings using only grouped training observations."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import early_stopping
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    ParameterSampler,
)
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import FEATURES


def estimator_grid(name: str) -> list[dict[str, Any]]:
    """Return Gaussian grid values or reproducible randomly sampled tree settings."""
    if name == "GLM":
        return [{f"estimator__{key}": values for key, values in CONFIG["glm"].items()}]
    settings = CONFIG["lgbm"]
    return list(
        ParameterSampler(
            {
                "learning_rate": loguniform(*settings["learning_rate"]),
                "num_leaves": randint(
                    settings["num_leaves"][0], settings["num_leaves"][1] + 1
                ),
                "min_child_weight": loguniform(*settings["min_child_weight"]),
                "min_child_samples": randint(
                    settings["min_child_samples"][0],
                    settings["min_child_samples"][1] + 1,
                ),
            },
            n_iter=settings["trials"],
            random_state=SEED,
        )
    )


def tune(
    name: str, train: pd.DataFrame, csv_path: Path
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit on train and save scores and selected settings to the specified CSV."""
    print(f"Tuning {name}: {csv_path.name}", flush=True)
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    if name == "GLM":
        search = GridSearchCV(
            pipeline(name, FEATURES),
            estimator_grid(name),
            cv=cv,
            scoring="neg_mean_squared_error",
            error_score="raise",
        )
        search.fit(train, train.log_trade, groups=train.pair_id)
        pd.DataFrame(search.cv_results_).to_csv(csv_path, index=False)
        params = {
            key.removeprefix("estimator__"): value
            for key, value in search.best_params_.items()
        }
        return search.best_estimator_, {
            "parameters": params,
            "cv_mse": float(-search.best_score_),
        }
    return tune_trees(train, csv_path, cv)


def tune_trees(
    train: pd.DataFrame, csv_path: Path, cv: GroupKFold
) -> tuple[Pipeline, dict[str, Any]]:
    """Score outer folds after early stopping on separate inner grouped holdouts.

    Preprocessing is fit only on the inner fit portion. The median of the winning
    trial's fold-specific best iterations sets the size of the final full refit.
    """
    settings = CONFIG["lgbm"]
    base = pipeline("LGBM", FEATURES)
    prepared_folds = []
    for fit_ids, val_ids in cv.split(train, groups=train.pair_id):
        outer_train, validation = train.iloc[fit_ids], train.iloc[val_ids]
        inner = GroupShuffleSplit(
            n_splits=1, test_size=settings["stopping_size"], random_state=SEED
        )
        fit, stop = next(inner.split(outer_train, groups=outer_train.pair_id))
        inner_train, stopping = outer_train.iloc[fit], outer_train.iloc[stop]
        preprocessor = clone(base[:-1])
        x_fit = preprocessor.fit_transform(inner_train, inner_train.log_trade)
        prepared_folds.append(
            (
                x_fit,
                inner_train.log_trade,
                preprocessor.transform(stopping),
                stopping.log_trade,
                preprocessor.transform(validation),
                validation.log_trade,
            )
        )
    records = []
    for trial, candidate in enumerate(estimator_grid("LGBM"), start=1):
        params = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in candidate.items()
        }
        errors, iterations = [], []
        for x_fit, y_fit, x_stop, y_stop, x_val, y_val in prepared_folds:
            estimator = clone(base[-1]).set_params(
                n_estimators=settings["max_estimators"], **params
            )
            estimator.fit(
                x_fit,
                y_fit,
                eval_X=x_stop,
                eval_y=y_stop,
                eval_metric="l2",
                callbacks=[early_stopping(settings["stopping_rounds"], verbose=False)],
            )
            iterations.append(estimator.best_iteration_)
            errors.append(
                float(np.mean((estimator.predict(x_val) - y_val.to_numpy()) ** 2))
            )
        mse = float(np.mean(errors))
        records.append(
            {
                "trial": trial,
                **params,
                "n_estimators": int(np.median(iterations)),
                "cv_mse": mse,
                **{f"fold_{idx}_mse": error for idx, error in enumerate(errors, 1)},
                **{
                    f"fold_{idx}_best_iteration": step
                    for idx, step in enumerate(iterations, 1)
                },
            }
        )
        print(
            f"{csv_path.stem} trial {trial}: MSE {mse:.4f}; iterations {iterations}",
            flush=True,
        )
        pd.DataFrame(records).to_csv(csv_path, index=False)
    winner = min(records, key=lambda row: row["cv_mse"])
    best = {key: winner[key] for key in [*estimator_grid("LGBM")[0], "n_estimators"]}
    return base.set_params(
        **{f"estimator__{key}": value for key, value in best.items()}
    ).fit(train, train.log_trade), {"parameters": best, "cv_mse": winner["cv_mse"]}
