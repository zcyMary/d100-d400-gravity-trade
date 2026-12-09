"""Select model settings using only grouped training observations."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed, parallel_config
from lightgbm import early_stopping
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    HalvingRandomSearchCV,
)
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import FEATURES


def estimator_grid() -> dict[str, list[float]]:
    """Address Gaussian grid values through their pipeline step."""
    return {f"estimator__{key}": values for key, values in CONFIG["glm"].items()}


def tree_distributions() -> dict[str, Any]:
    """Return the four distributions shared by all halving rounds."""
    settings = CONFIG["lgbm"]
    return {
        "estimator__learning_rate": loguniform(*settings["learning_rate"]),
        "estimator__num_leaves": randint(
            settings["num_leaves"][0], settings["num_leaves"][1] + 1
        ),
        "estimator__min_child_weight": loguniform(*settings["min_child_weight"]),
        "estimator__min_child_samples": randint(
            settings["min_child_samples"][0], settings["min_child_samples"][1] + 1
        ),
    }


def tuning_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Select complete training pairs with the experiment seed."""
    fraction = CONFIG["tuning_fraction"]
    if fraction == 1:
        return train
    splitter = GroupShuffleSplit(n_splits=1, train_size=fraction, random_state=SEED)
    selected, _ = next(splitter.split(train, groups=train.pair_id))
    return train.iloc[selected]


def tune(
    name: str, train: pd.DataFrame, csv_path: Path
) -> tuple[Pipeline, dict[str, Any]]:
    """Select settings on sampled training pairs and refit on all training rows."""
    sample = tuning_sample(train)
    print(
        f"Tuning {name}: {len(sample):,} rows / {sample.pair_id.nunique():,} pairs",
        flush=True,
    )
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    if name == "GLM":
        base = pipeline(name, FEATURES)
        search = GridSearchCV(
            base,
            estimator_grid(),
            cv=cv,
            scoring="neg_mean_squared_error",
            error_score="raise",
            refit=False,
        )
        search.fit(sample, sample.log_trade, groups=sample.pair_id)
        pd.DataFrame(search.cv_results_).to_csv(csv_path, index=False)
        params = {
            key.removeprefix("estimator__"): value
            for key, value in search.best_params_.items()
        }
        fitted = base.set_params(**search.best_params_).fit(train, train.log_trade)
        selection = {"parameters": params, "cv_mse": float(-search.best_score_)}
    else:
        fitted, selection = tune_trees(sample, csv_path, cv, train)
    selection.update(
        tuning_rows=len(sample),
        tuning_pairs=int(sample.pair_id.nunique()),
        refit_rows=len(train),
    )
    return fitted, selection


TreeFold = tuple[Any, pd.Series, Any, pd.Series, Any, pd.Series]


def prepare_tree_folds(
    train: pd.DataFrame, base: Pipeline, cv: GroupKFold
) -> list[TreeFold]:
    """Cache fold-local matrices for fitting, early stopping, and outer scoring."""
    settings = CONFIG["lgbm"]
    prepared_folds: list[TreeFold] = []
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
    return prepared_folds


def trial_resources(base: Pipeline) -> tuple[Pipeline, int]:
    """Allocate the configured total CPU budget among independent fits."""
    settings = CONFIG["lgbm"]
    budget = cpu_count() if settings["threads"] == -1 else settings["threads"]
    workers = max(1, min(settings["parallel_trials"], budget // 2))
    return clone(base).set_params(estimator__n_jobs=max(1, budget // workers)), workers


def tree_trial(
    base: Pipeline, folds: list[TreeFold], params: dict[str, Any], limit: int
) -> tuple[list[float], list[int]]:
    """Fit the candidate at each fold's inner holdout and score its outer fold."""
    errors: list[float] = []
    iterations: list[int] = []
    for x_fit, y_fit, x_stop, y_stop, x_val, y_val in folds:
        estimator = clone(base[-1]).set_params(n_estimators=limit, **params)
        estimator.fit(
            x_fit,
            y_fit,
            eval_X=x_stop,
            eval_y=y_stop,
            eval_metric="l2",
            callbacks=[
                early_stopping(
                    CONFIG["lgbm"]["stopping_rounds"],
                    min_delta=CONFIG["lgbm"]["stopping_min_delta"],
                    verbose=False,
                )
            ],
        )
        iterations.append(estimator.best_iteration_)
        errors.append(
            float(np.mean((estimator.predict(x_val) - y_val.to_numpy()) ** 2))
        )
    return errors, iterations


def tune_trees(
    train: pd.DataFrame, csv_path: Path, cv: GroupKFold, refit_data: pd.DataFrame
) -> tuple[Pipeline, dict[str, Any]]:
    """Choose LightGBM settings by standard grouped successive halving.

    Halving allocates more trees to surviving candidates while keeping each
    grouped fold's rows fixed. Only the selected settings are calibrated with
    fold-local early stopping; their median best iteration sets the full refit.
    """
    settings = CONFIG["lgbm"]
    base = pipeline("LGBM", FEATURES)
    worker_base, workers = trial_resources(base)
    search = HalvingRandomSearchCV(
        worker_base,
        tree_distributions(),
        n_candidates=settings["trials"],
        factor=settings["halving_factor"],
        resource="estimator__n_estimators",
        min_resources=settings["search_initial_estimators"],
        max_resources=settings["max_estimators"],
        random_state=SEED,
        cv=cv,
        scoring="neg_mean_squared_error",
        error_score="raise",
        refit=False,
        return_train_score=False,
        n_jobs=workers,
        verbose=1,
    )
    with parallel_config(backend="threading"):
        search.fit(train, train.log_trade, groups=train.pair_id)
    pd.DataFrame(search.cv_results_).to_csv(csv_path, index=False)
    params = {
        key.removeprefix("estimator__"): value.item()
        if isinstance(value, np.generic)
        else value
        for key, value in search.best_params_.items()
        if key != "estimator__n_estimators"
    }
    folds = prepare_tree_folds(train, base, cv)
    limit = settings["max_estimators"]
    checks = Parallel(n_jobs=workers, prefer="threads")(
        delayed(tree_trial)(worker_base, [fold], params, limit) for fold in folds
    )
    errors, iterations = zip(
        *(
            (fold_errors[0], fold_iterations[0])
            for fold_errors, fold_iterations in checks
        ),
        strict=True,
    )
    best = {**params, "n_estimators": int(np.median(iterations))}
    print(f"Selected candidate early-stopping iterations: {iterations}", flush=True)
    model = base.set_params(
        **{f"estimator__{key}": value for key, value in best.items()}
    )
    return model.fit(refit_data, refit_data.log_trade), {
        "parameters": best,
        "cv_mse": float(np.mean(errors)),
        "search_cv_mse": float(-search.best_score_),
        "search_tree_budget": int(search.best_params_["estimator__n_estimators"]),
        "early_stopping_fold_iterations": list(iterations),
        "iteration_cap": limit,
        "median_in_stopping_window": bool(
            np.median(iterations) > limit - settings["stopping_rounds"]
        ),
    }
