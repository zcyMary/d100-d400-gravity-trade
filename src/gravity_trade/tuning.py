"""Select model settings using only grouped training observations."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import cpu_count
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
            estimator_grid(name),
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


def finalize_trees(
    train: pd.DataFrame,
    base: Pipeline,
    folds: list[TreeFold],
    records: list[dict[str, Any]],
    csv_path: Path,
) -> tuple[Pipeline, dict[str, Any]]:
    """Extend the winner's iteration budget when its median is near the cap.

    Candidate ranking uses the same initial budget for all configurations. Only
    the selected candidate is rescored with the larger limit if necessary.
    """
    settings = CONFIG["lgbm"]
    winner = min(records, key=lambda row: row["cv_mse"])
    params = {key: winner[key] for key in estimator_grid("LGBM")[0]}
    iterations = [
        int(winner[f"fold_{idx}_best_iteration"]) for idx in range(1, len(folds) + 1)
    ]
    limit = settings["max_estimators"]
    validation_mse = float(winner["cv_mse"])
    if (
        settings["extended_estimators"] > limit
        and np.median(iterations) > limit - settings["stopping_rounds"]
    ):
        limit = settings["extended_estimators"]
        errors, iterations = tree_trial(base, folds, params, limit)
        validation_mse = float(np.mean(errors))
        winner["extended_cv_mse"] = validation_mse
        winner["extended_n_estimators"] = int(np.median(iterations))
        for idx, (error, step) in enumerate(zip(errors, iterations, strict=True), 1):
            winner[f"extended_fold_{idx}_mse"] = error
            winner[f"extended_fold_{idx}_best_iteration"] = step
        print(
            f"{csv_path.stem} extended trial {winner['trial']}: {iterations}",
            flush=True,
        )
    pd.DataFrame(records).to_csv(csv_path, index=False)
    best = {**params, "n_estimators": int(np.median(iterations))}
    model = base.set_params(
        **{f"estimator__{key}": value for key, value in best.items()}
    )
    return model.fit(train, train.log_trade), {
        "parameters": best,
        "cv_mse": validation_mse,
        "initial_cv_mse": float(winner["cv_mse"]),
        "iteration_cap": limit,
        "median_in_stopping_window": bool(
            np.median(iterations) > limit - settings["stopping_rounds"]
        ),
    }


def tune_trees(
    train: pd.DataFrame, csv_path: Path, cv: GroupKFold, refit_data: pd.DataFrame
) -> tuple[Pipeline, dict[str, Any]]:
    """Score outer folds after early stopping on separate inner grouped holdouts.

    Preprocessing is fit only on the inner fit portion. The median of the winning
    trial's fold-specific best iterations sets the size of the final full refit.
    """
    settings = CONFIG["lgbm"]
    base = pipeline("LGBM", FEATURES)
    folds = prepare_tree_folds(train, base, cv)
    records = [
        {
            "trial": trial,
            **{
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in candidate.items()
            },
        }
        for trial, candidate in enumerate(estimator_grid("LGBM"), start=1)
    ]
    keys = list(estimator_grid("LGBM")[0])
    finalists = screen_trials(base, folds[0], records, keys, csv_path)
    worker_base, workers = trial_resources(base)
    print(
        f"LightGBM search: {workers} parallel trial slots, "
        f"{worker_base[-1].n_jobs} threads per fit",
        flush=True,
    )

    def score_finalist(row: dict[str, Any]) -> tuple[list[float], list[int]]:
        params = {key: row[key] for key in keys}
        return tree_trial(worker_base, folds, params, settings["max_estimators"])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        evaluations = executor.map(score_finalist, finalists)
        for row, (errors, iterations) in zip(finalists, evaluations, strict=True):
            mse = float(np.mean(errors))
            row.update(
                n_estimators=int(np.median(iterations)),
                cv_mse=mse,
                **{f"fold_{idx}_mse": error for idx, error in enumerate(errors, 1)},
                **{
                    f"fold_{idx}_best_iteration": step
                    for idx, step in enumerate(iterations, 1)
                },
            )
            print(
                f"{csv_path.stem} trial {row['trial']}: MSE {mse:.4f}; iterations {iterations}",
                flush=True,
            )
            pd.DataFrame(records).to_csv(csv_path, index=False)
    model, selection = finalize_trees(refit_data, base, folds, finalists, csv_path)
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return model, selection


def screen_trials(
    base: Pipeline,
    fold: TreeFold,
    records: list[dict[str, Any]],
    keys: list[str],
    csv_path: Path,
) -> list[dict[str, Any]]:
    """Screen on one grouped fold, then promote finalists for all-fold scoring.

    A common shrinkage budget gives slower learning rates more rounds, and
    the configured low-rate finalist slots preserve slower candidates.
    """
    settings = CONFIG["lgbm"]
    if len(records) <= settings["finalists"]:
        return records
    worker_base, workers = trial_resources(base)

    def score_screen(row: dict[str, Any]) -> tuple[float, int, int]:
        cap = min(
            settings["max_estimators"],
            int(np.ceil(settings["screening_shrinkage"] / row["learning_rate"])),
        )
        errors, iterations = tree_trial(
            worker_base, [fold], {key: row[key] for key in keys}, cap
        )
        return errors[0], iterations[0], cap

    with ThreadPoolExecutor(max_workers=workers) as executor:
        evaluations = executor.map(score_screen, records)
        for row, (mse, iteration, cap) in zip(records, evaluations, strict=True):
            row.update(screen_mse=mse, screen_iteration=iteration, screen_cap=cap)
            print(
                f"{csv_path.stem} screened {row['trial']}/{len(records)}: {mse:.4f}",
                flush=True,
            )
            pd.DataFrame(records).to_csv(csv_path, index=False)
    ranked = sorted(records, key=lambda row: row["screen_mse"])
    low_rate = [
        row for row in ranked if row["learning_rate"] < settings["low_rate_cutoff"]
    ][: min(settings["low_rate_finalists"], settings["finalists"])]
    promoted = (
        low_rate
        + [row for row in ranked if row not in low_rate][
            : settings["finalists"] - len(low_rate)
        ]
    )
    for row in records:
        row["promoted"] = row in promoted
    return promoted
