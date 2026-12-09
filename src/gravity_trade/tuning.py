"""Select model settings using only grouped training observations."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from lightgbm import early_stopping
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
)
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import FEATURES


def estimator_grid(name: str = "GLM") -> dict[str, Any]:
    """Return Gaussian penalty settings and spline knots for the nonlinear GLM.

    Args:
        name: Model name or source feature key, as applicable.

    Returns:
        Grid-search dimension names and candidate values.
    """
    grid = {
        f"estimator__{key}": values
        for key, values in CONFIG["glm"].items()
        if key != "n_knots"
    }
    if name == "GLM":
        grid["features__spline__basis__n_knots"] = CONFIG["glm"]["n_knots"]
    return grid


def tuning_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Select complete training pairs with the experiment seed.

    Args:
        train: Prepared observations assigned to training.

    Returns:
        Complete records for the sampled training pairs.
    """
    fraction = CONFIG["tuning_fraction"]
    if fraction == 1:
        return train
    splitter = GroupShuffleSplit(n_splits=1, train_size=fraction, random_state=SEED)
    selected, _ = next(splitter.split(train, groups=train.pair_id))
    return train.iloc[selected]


def tune(
    name: str, train: pd.DataFrame, csv_path: Path
) -> tuple[Pipeline, dict[str, Any]]:
    """Select settings on sampled training pairs and refit on all training rows.

    Args:
        name: Model name or source feature key, as applicable.
        train: Prepared observations assigned to training.
        csv_path: Destination for the complete tuning trial table.

    Returns:
        Best pipeline refitted on full training data and its search metadata.
    """
    sample = tuning_sample(train)
    print(
        f"Tuning {name}: {len(sample):,} rows / {sample.pair_id.nunique():,} pairs",
        flush=True,
    )
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    if name in {"GLM", "GLM-linear"}:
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
            key.removeprefix("estimator__").removeprefix(
                "features__spline__basis__"
            ): value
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
    """Cache fold-local matrices for fitting, early stopping, and outer scoring.

    Args:
        train: Prepared observations assigned to training.
        base: An unfitted pipeline whose preprocessors and estimator can be cloned.
        cv: Group-aware splitter for the tuning sample.

    Returns:
        Transformed inner-fit, early-stop, and outer-score data for each fold.
    """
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


def tune_trees(
    train: pd.DataFrame, csv_path: Path, cv: GroupKFold, refit_data: pd.DataFrame
) -> tuple[Pipeline, dict[str, Any]]:
    """Select settings with Optuna, then refit at the median stopping round.

    Trials run sequentially so TPE and pruning see trials in a fixed order.
    The first fold supplies the pruning signal. After it completes, the
    remaining folds can run concurrently and are scored in split order.

    Args:
        train: Prepared observations assigned to training.
        csv_path: Destination for the complete tuning trial table.
        cv: Group-aware splitter for the tuning sample.
        refit_data: Complete primary training frame for the selected estimator refit.

    Returns:
        Refitted LightGBM pipeline and the winning Optuna trial metadata.
    """
    settings = CONFIG["lgbm"]
    base = pipeline("LGBM", FEATURES)
    folds = prepare_tree_folds(train, base, cv)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=settings["pruning_startup_trials"],
        n_warmup_steps=settings["pruning_warmup_rounds"],
        interval_steps=settings["pruning_interval"],
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    threads = settings["threads"]
    fold_workers = min(len(folds) - 1, threads)

    def objective(trial: optuna.Trial) -> float:
        """Execute the objective step.

        Args:
            trial: Optuna trial receiving parameters, intermediate losses, and
                metadata.

        Returns:
            Mean log-trade MSE across all outer folds for an unpruned trial.
        """
        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", *settings["learning_rate"], log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", *settings["num_leaves"]),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", *settings["min_child_weight"], log=True
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", *settings["min_child_samples"]
            ),
        }

        def prune(env: Any) -> None:
            """Execute the prune step.

            Args:
                env: LightGBM callback state containing the current evaluation metrics.

            Returns:
                None.
            """
            if env.iteration % settings["pruning_interval"]:
                return
            trial.report(float(env.evaluation_result_list[0][2]), env.iteration)
            if trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at tree {env.iteration + 1}")

        def fit_fold(
            fold: TreeFold, *, jobs: int, monitor: bool = False
        ) -> tuple[float, int]:
            """Fit one fold and score its outer validation set.

            Args:
                fold: Prepared fit, stopping, and outer validation matrices.
                jobs: Fixed LightGBM thread count allocated to this fold.
                monitor: Whether to report the trajectory to Optuna for pruning.

            Returns:
                Outer log-trade MSE and the best boosting iteration.
            """
            x_fit, y_fit, x_stop, y_stop, x_val, y_val = fold
            model = clone(base[-1]).set_params(
                n_estimators=settings["max_estimators"], n_jobs=jobs, **params
            )
            callbacks: list[Any] = [
                early_stopping(
                    settings["stopping_rounds"],
                    min_delta=settings["stopping_min_delta"],
                    verbose=False,
                )
            ]
            if monitor:
                callbacks.append(prune)
            model.fit(
                x_fit,
                y_fit,
                eval_X=x_stop,
                eval_y=y_stop,
                eval_metric="l2",
                callbacks=callbacks,
            )
            error = float(np.mean((model.predict(x_val) - y_val.to_numpy()) ** 2))
            return error, int(model.best_iteration_)

        first = fit_fold(folds[0], jobs=threads, monitor=True)
        with ThreadPoolExecutor(max_workers=fold_workers) as executor:
            score_fold = partial(fit_fold, jobs=threads // fold_workers)
            remaining = list(executor.map(score_fold, folds[1:]))
        scores = [first, *remaining]
        errors = [error for error, _ in scores]
        iterations = [iteration for _, iteration in scores]
        trial.set_user_attr("fold_mse", errors)
        trial.set_user_attr("fold_iterations", iterations)
        return float(np.mean(errors))

    study.optimize(objective, n_trials=settings["trials"], n_jobs=1)
    study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state")
    ).to_csv(csv_path, index=False)
    winner = study.best_trial
    iterations = winner.user_attrs["fold_iterations"]
    best = {**winner.params, "n_estimators": int(np.median(iterations))}
    model = base.set_params(
        **{f"estimator__{key}": value for key, value in best.items()}
    )
    return model.fit(refit_data, refit_data.log_trade), {
        "parameters": best,
        "cv_mse": winner.value,
        "optuna_trial": winner.number,
        "early_stopping_fold_iterations": iterations,
        "iteration_cap": settings["max_estimators"],
        "completed_trials": sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        ),
        "attempted_trials": len(study.trials),
    }
