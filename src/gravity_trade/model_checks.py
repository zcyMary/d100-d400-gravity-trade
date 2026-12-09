"""Reference-style boosting and partial-dependence checks."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import record_evaluation
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.evaluation import dependence
from gravity_trade.models import pipeline
from gravity_trade.plotting import plot_learning_curve
from gravity_trade.preprocessing import FEATURES
from gravity_trade.tuning import prepare_tree_folds, tuning_sample


def stopping_point(loss: np.ndarray, patience: int, minimum: float) -> tuple[int, int]:
    """Apply LightGBM's improvement rule to a recorded validation loss trajectory.

    Args:
        loss: Loss in training order, starting at the first tree.
        patience: Maximum number of trees without a qualifying improvement.
        minimum: Strict minimum improvement over the last accepted best loss.

    Returns:
        One-based best and stopping iterations.
    """
    best_round = 1
    best_loss = float("inf")
    for step, current in enumerate(loss, start=1):
        if current < best_loss - minimum:
            best_round, best_loss = step, current
        if step - best_round >= patience:
            return best_round, step
    return best_round, len(loss)


def learning_curve(train: pd.DataFrame, parameters: dict[str, Any], out: Path) -> None:
    """Replay one inner split beyond both early-stopping thresholds.

    Args:
        train: Main training data, before grouped subsampling.
        parameters: Selected LightGBM parameters including the refit tree count.
        out: Folder receiving the diagnostic tables and figure.

    Returns:
        None.
    """
    subset = tuning_sample(train)
    settings = CONFIG["lgbm"]
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    base = pipeline("LGBM", FEATURES)
    x, y, x_val, y_val, _, _ = prepare_tree_folds(subset, base, cv)[0]
    params = {
        name: value for name, value in parameters.items() if name != "n_estimators"
    }
    model = clone(base[-1]).set_params(
        n_estimators=settings["max_estimators"], **params
    )
    history: dict[str, Any] = {}
    model.fit(
        x,
        y,
        eval_X=(x, x_val),
        eval_y=(y, y_val),
        eval_names=["training", "validation"],
        eval_metric="l2",
        callbacks=[record_evaluation(history)],
    )
    trace = pd.DataFrame(
        {
            "iteration": np.arange(1, len(history["training"]["l2"]) + 1),
            "train_mse": history["training"]["l2"],
            "validation_mse": history["validation"]["l2"],
        }
    )
    markers = []
    for delta in sorted({0.0, 0.002, float(settings["stopping_min_delta"])}):
        best, stop = stopping_point(
            trace.validation_mse.to_numpy(), settings["stopping_rounds"], delta
        )
        markers.append(
            {
                "min_delta": delta,
                "best_iteration": best,
                "stopping_iteration": stop,
                "best_at_stop_mse": float(trace.validation_mse.iloc[best - 1]),
                "best_after_stop_mse": float(trace.validation_mse.iloc[stop:].min())
                if stop < len(trace)
                else float("nan"),
            }
        )
    marks = pd.DataFrame(markers)
    trace.to_csv(out / "learning_curve.csv", index=False)
    marks.to_csv(out / "learning_curve_stops.csv", index=False)
    plot_learning_curve(trace, marks, out)


def validate_dalex_pdp(
    model: Pipeline,
    sample: pd.DataFrame,
    feature: str = "log_dist",
) -> pd.DataFrame:
    """Compare hand-written and DALEX PDPs on exactly the same rows and grid.

    Args:
        model: Fitted prediction pipeline with remoteness already materialized.
        sample: Evaluation frame including log_trade and predictors.
        feature: Numeric feature whose response is checked.

    Returns:
        Matching grid points, predictions, and absolute differences.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API",
            category=UserWarning,
            module=r"dalex\._global_checks",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"invalid escape sequence '\\[.]'",
            category=SyntaxWarning,
            module=r"(dalex\._explainer\.helper|.*[\\/]dalex[\\/]_explainer[\\/]helper)$",
        )
        import dalex as dx

    cohort = sample.iloc[:2000].reset_index(drop=True)
    observed = cohort.drop(columns="log_trade")
    manual = dependence(observed, {"LGBM": model}, [feature]).sort_values("value")
    explainer = dx.Explainer(
        model,
        data=observed,
        y=cohort.log_trade.to_numpy(),
        predict_function=lambda estimator, frame: estimator.predict(frame),
        model_type="regression",
        verbose=False,
    )
    # DALEX 1.7 emits this notice for custom grids even when variables is omitted.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Parameter .variable_splits. overrides .variables.",
            category=UserWarning,
            module=r"dalex\.predict_explanations\._ceteris_paribus\.checks",
        )
        profile = explainer.model_profile(
            type="partial",
            N=None,
            variable_splits={feature: manual.value.to_numpy()},
            verbose=False,
        ).result.sort_values("_x_")
    np.testing.assert_allclose(
        manual.value.to_numpy(), profile["_x_"].to_numpy(dtype=float)
    )
    result = pd.DataFrame(
        {
            "feature": feature,
            "value": manual.value.to_numpy(),
            "manual_pdp": manual["mean"].to_numpy(),
            "dalex_pdp": profile["_yhat_"].to_numpy(dtype=float),
        }
    )
    result["absolute_difference"] = (result.manual_pdp - result.dalex_pdp).abs()
    np.testing.assert_allclose(result.manual_pdp, result.dalex_pdp, rtol=0, atol=1e-9)
    return result
