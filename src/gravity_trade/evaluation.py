"""Compute held-out metrics and model interpretation tables."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.plotting import (
    eda,
    plot_lorenz,
    plot_pdp,
    plot_predictions,
    plot_remoteness_ale,
    plot_shap,
    response_checks,
)
from gravity_trade.preprocessing import (
    CONTEXT,
    CORE,
    COUNTRY_EFFECTS,
    FEATURES,
    GLM_FEATURES,
    LINKS,
    MULTILATERAL,
    POLICIES,
)


def grouped_errors(combined: pd.DataFrame, out: Path, rng: np.random.Generator) -> None:
    """Save pair averages, subgroup errors and a paired bootstrap interval.

    Args:
        combined: Evaluation rows with actual values, model predictions, and pair
            IDs.
        out: Destination directory for generated tables or figures.
        rng: Seeded random generator for resampling.

    Returns:
        None.
    """
    combined["distance_bin"] = pd.qcut(combined.distance, 5, duplicates="drop")
    combined["exporter_gdp_bin"] = pd.qcut(combined.gdp, 5, duplicates="drop")
    for name in ("GLM", "LGBM"):
        combined[f"{name}_sqerr"] = (combined[name] - combined.actual) ** 2
    errors = ["GLM_sqerr", "LGBM_sqerr"]
    by_pair = combined.groupby("pair")[["actual", "GLM", "LGBM"]].mean()
    by_pair.to_csv(out / "pair_means.csv")
    for grouping in (["year"], ["distance_bin", "exporter_gdp_bin"]):
        combined.groupby(grouping, observed=True)[errors].agg(["size", "mean"]).to_csv(
            out / f"errors_{grouping[0]}.csv"
        )
    combined["difference"] = combined.GLM_sqerr - combined.LGBM_sqerr
    clusters = combined.groupby("pair").difference.agg(["sum", "size"]).to_numpy()
    draws = []
    for _ in range(CONFIG["bootstrap_repeats"]):
        picked = clusters[rng.integers(len(clusters), size=len(clusters))]
        draws.append(picked[:, 0].sum() / picked[:, 1].sum())
    pd.Series(
        {
            "delta_mse": combined.difference.mean(),
            "lo_95": np.quantile(draws, 0.025),
            "hi_95": np.quantile(draws, 0.975),
        }
    ).to_csv(out / "bootstrap.csv", header=["value"])


def accumulated_local_effects(
    sample: pd.DataFrame,
    fitted: dict[str, Pipeline],
    feature: str,
) -> pd.DataFrame:
    """Average local prediction changes in occupied quantile bins, then center.

    Args:
        sample: Evaluation or tuning observations in the preparation format.
        fitted: Fitted prediction pipelines indexed by estimator name.
        feature: Name of the single predictor being diagnosed.

    Returns:
        Midpoints and centered local effects for each estimator.
    """
    values = sample[feature].dropna()
    edges = (
        np.unique(values.quantile(np.linspace(0, 1, 21)))
        if len(values)
        else np.array([])
    )
    records: list[dict[str, Any]] = []
    if len(edges) < 2:
        return pd.DataFrame(columns=["model", "feature", "value", "effect"])
    observed = sample.loc[values.index].copy()
    intervals = pd.cut(values, edges, include_lowest=True, labels=False)
    for name, model in fitted.items():
        increments, counts, locations = [], [], []
        for index, rows in observed.groupby(intervals, observed=True):
            low, high = edges[index : index + 2]
            increments.append(
                np.mean(
                    model.predict(rows.assign(**{feature: high}))
                    - model.predict(rows.assign(**{feature: low}))
                )
            )
            counts.append(len(rows))
            locations.append((low + high) / 2)
        accumulated = np.cumsum(increments) - np.asarray(increments) / 2
        centered = accumulated - np.average(accumulated, weights=counts)
        records.extend(
            {"model": name, "feature": feature, "value": x, "effect": effect}
            for x, effect in zip(locations, centered, strict=True)
        )
    return pd.DataFrame(records)


def coefficients(fitted: dict[str, Pipeline], out: Path) -> None:
    """Export Gaussian coefficients in original units and boosted split gain.

    Args:
        fitted: Fitted prediction pipelines indexed by estimator name.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    linear_features = fitted["GLM"].named_steps["features"]
    linear_coefficients = fitted["GLM"].named_steps["estimator"].coef_.copy()
    for block in ("numeric", "spline"):
        positions = linear_features.output_indices_[block]
        if positions.stop > positions.start:
            scaler = linear_features.named_transformers_[block].named_steps["scale"]
            linear_coefficients[positions] /= scaler.scale_
    pd.Series(
        linear_coefficients,
        index=linear_features.get_feature_names_out(),
        name="coefficient_original_feature_units",
    ).to_csv(out / "glm_coefficients.csv")
    raw_gain = (
        fitted["LGBM"].named_steps["estimator"].booster_.feature_importance("gain")
    )
    transformed = fitted["LGBM"].named_steps["features"].get_feature_names_out()
    pd.Series(raw_gain, index=transformed, name="gain").sort_values(
        ascending=False
    ).to_csv(out / "tree_gain.csv")


def calibration_table(actual: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Return mean observed and predicted values within prediction ventiles.

    Args:
        actual: Observed values in row order.
        predicted: Predicted values aligned with observed observations.

    Returns:
        Mean observed and predicted values by prediction bin.
    """
    bins = pd.DataFrame({"actual": actual, "prediction": predicted})
    if bins.prediction.nunique() == 1:
        bins["bin"] = 0
    else:
        bins["bin"] = pd.qcut(predicted, 20, duplicates="drop", labels=False)
    return bins.groupby("bin").mean()


def importance_tables(
    sample: pd.DataFrame,
    fitted: dict[str, Pipeline],
    out: Path,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compute individual and block permutation losses on a fixed holdout sample.

    Args:
        sample: Evaluation or tuning observations in the preparation format.
        fitted: Fitted prediction pipelines indexed by estimator name.
        out: Destination directory for generated tables or figures.
        rng: Seeded random generator for resampling.

    Returns:
        Individual permutation losses ranked by LightGBM.
    """
    individual = {}
    grouped = []
    for name, model in fitted.items():
        columns = GLM_FEATURES if name == "GLM" else FEATURES
        result = permutation_importance(
            model,
            sample[columns],
            sample.log_trade,
            n_repeats=3,
            random_state=SEED,
            scoring="neg_mean_squared_error",
        )
        individual[name] = pd.Series(result.importances_mean, index=columns)
        base = score(sample.log_trade, model.predict(sample))["mse"]
        multilateral = (
            ("Exporter and importer fixed effects", COUNTRY_EFFECTS)
            if name == "GLM"
            else ("Remoteness", MULTILATERAL)
        )
        blocks = (
            ("Core", CORE),
            ("Links", LINKS),
            ("Policy", POLICIES),
            multilateral,
            ("Context", CONTEXT),
        )
        for block, features in blocks:
            errors = []
            for _ in range(3):
                changed = sample.copy()
                indices = rng.permutation(len(sample))
                for feature in features:
                    changed[feature] = sample[feature].to_numpy()[indices]
                errors.append(
                    score(sample.log_trade, model.predict(changed))["mse"] - base
                )
            grouped.append(
                {"model": name, "block": block, "mse_increase": np.mean(errors)}
            )
    frame = pd.DataFrame(individual).sort_values("LGBM", ascending=False)
    frame.to_csv(out / "importance.csv")
    pd.DataFrame(grouped).to_csv(out / "block_importance.csv", index=False)
    return frame


def dependence(
    sample: pd.DataFrame, fitted: dict[str, Pipeline], features: list[str]
) -> pd.DataFrame:
    """Average model responses on a grid for the ranked predictive inputs.

    Args:
        sample: Evaluation or tuning observations in the preparation format.
        fitted: Fitted prediction pipelines indexed by estimator name.
        features: Names of the predictors to include, in order.

    Returns:
        Mean predictions on every predictor value in the supplied grids.
    """
    sample = sample.iloc[:2500]
    rows: list[dict[str, Any]] = []
    for feature in features:
        observed = sample[feature].dropna()
        values = (
            np.unique(observed.quantile(np.linspace(0.05, 0.95, 16)))
            if pd.api.types.is_numeric_dtype(observed)
            else observed.value_counts().head(8).index
        )
        for name, model in fitted.items():
            for value in values:
                estimate = model.predict(sample.assign(**{feature: value})).mean()
                rows.append(
                    {
                        "feature": feature,
                        "value": value,
                        "model": name,
                        "mean": estimate,
                    }
                )
    return pd.DataFrame(rows)


def diagnostics(
    data: pd.DataFrame,
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    fitted: dict[str, Pipeline],
    out: Path,
) -> None:
    """Save figures, calibration, importance, bootstrap, subgroup errors and PDP.

    Args:
        data: Input observations in the format described above.
        test: Prepared observations assigned to the evaluation partition.
        predictions: Predicted values indexed by estimator name.
        fitted: Fitted prediction pipelines indexed by estimator name.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    eda(data, out)
    estimates = {name: predictions[name] for name in fitted}
    plot_predictions(test.log_trade, estimates, out)
    actual_levels = test.tradeflow_baci.to_numpy()
    curves = {
        name: lorenz_curve(actual_levels, predictions[name])
        for name in ("GLM", "LGBM", "Core OLS")
    }
    curves["Oracle"] = lorenz_curve(actual_levels, actual_levels)
    values = {
        name: normalized_gini(actual_levels, predictions[name])
        for name in ("GLM", "LGBM", "Core OLS")
    }
    plot_lorenz(curves, {**values, "Oracle": 1.0, "Random": 0.0}, out)
    combined = pd.DataFrame(
        {
            "pair": test.pair_id,
            "year": test.year,
            "distance": test.log_dist,
            "gdp": test.log_gdp_o_lag,
            "actual": test.log_trade,
            **estimates,
        }
    )
    calibration = [
        calibration_table(test.log_trade.to_numpy(), pred).assign(model=name)
        for name, pred in estimates.items()
    ]
    pd.concat(calibration).to_csv(out / "calibration.csv")
    rng = np.random.default_rng(SEED)
    raw_sample = test.sample(
        min(len(test), CONFIG["diagnostic_sample"]), random_state=SEED
    )
    sample = fitted["LGBM"].named_steps["remoteness"].transform(raw_sample)
    predictors = {name: model[1:] for name, model in fitted.items()}
    importance = importance_tables(sample, predictors, out, rng)
    grid = pd.concat(
        [
            dependence(
                sample,
                {"LGBM": predictors["LGBM"]} if feature in MULTILATERAL else predictors,
                [feature],
            )
            for feature in importance.head(5).index
        ],
        ignore_index=True,
    )
    grid.to_csv(out / "pdp.csv", index=False)
    detail = sample.sample(min(len(sample), 8), random_state=SEED)
    ice_rows: list[dict[str, Any]] = []
    for feature, group in grid.groupby("feature", sort=False):
        if not pd.api.types.is_numeric_dtype(detail[feature]):
            continue
        for value in group.loc[group.model.eq("LGBM"), "value"]:
            predictions_at_value = predictors["LGBM"].predict(
                detail.assign(**{feature: value})
            )
            ice_rows.extend(
                {
                    "feature": feature,
                    "value": value,
                    "observation": i,
                    "prediction": pred,
                }
                for i, pred in enumerate(predictions_at_value)
            )
    ice = pd.DataFrame(
        ice_rows, columns=["feature", "value", "observation", "prediction"]
    )
    ice.to_csv(out / "ice.csv", index=False)
    plot_pdp(grid, out, ice)
    explain = raw_sample.iloc[:300]
    tree = fitted["LGBM"]
    x = tree[:-1].transform(explain)
    native = tree[-1].booster_.predict(x, pred_contrib=True, num_threads=3)
    if hasattr(native, "toarray"):
        native = native.toarray()
    if hasattr(x, "toarray"):
        x = x.toarray()
    names = tree.named_steps["features"].get_feature_names_out().tolist()
    plot_shap(np.asarray(native)[:, :-1], np.asarray(x), names, out)
    coefficients(fitted, out)
    grouped_errors(combined, out, rng)
    distance = accumulated_local_effects(sample, predictors, "log_dist")
    distance.drop(columns="feature").rename(columns={"value": "log_dist"}).to_csv(
        out / "ale_distance.csv", index=False
    )
    pd.concat(
        [
            accumulated_local_effects(sample, {"LGBM": predictors["LGBM"]}, feature)
            for feature in MULTILATERAL
        ]
    ).to_csv(out / "ale_remoteness.csv", index=False)
    response_checks(out)
    plot_remoteness_ale(out)


def lorenz_curve(actual: np.ndarray, rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative population and actual trade ranked by increasing score.

    Args:
        actual: Observed values in row order.
        rank: Ranking score aligned with observed trade amounts.

    Returns:
        Cumulative observation shares and cumulative trade shares.
    """
    if len(actual) != len(rank) or len(actual) == 0:
        raise ValueError("Actual values and ranks must be nonempty and aligned.")
    if (
        not np.isfinite(actual).all()
        or not np.isfinite(rank).all()
        or (actual < 0).any()
    ):
        raise ValueError("Gini requires finite scores and nonnegative actual amounts.")
    order = np.argsort(rank, kind="stable")
    sorted_rank = rank[order]
    breaks = np.flatnonzero(np.r_[sorted_rank[1:] != sorted_rank[:-1], True])
    x = np.r_[0.0, (breaks + 1) / len(actual)]
    total = actual.sum()
    if total == 0:
        return x, x.copy()
    return x, np.r_[0.0, np.cumsum(actual[order])[breaks] / total]


def normalized_gini(actual: np.ndarray, rank: np.ndarray) -> float:
    """Divide ranking Gini by the perfect observed-trade ranking Gini.

    Args:
        actual: Observed values in row order.
        rank: Ranking score aligned with observed trade amounts.

    Returns:
        Concentration-based Gini normalized by the oracle ranking.
    """
    x, y = lorenz_curve(actual, rank)
    ideal_x, ideal_y = lorenz_curve(actual, actual)
    denominator = 0.5 - np.trapezoid(ideal_y, ideal_x)
    if np.isclose(denominator, 0):
        return float("nan")
    return float((0.5 - np.trapezoid(y, x)) / denominator)


def score(
    y: pd.Series, pred: np.ndarray, *, actual_levels: np.ndarray | None = None
) -> dict[str, float]:
    """Return R², mean and root mean squared error, MAE and signed bias.

    y must give actual observations in the same positional order as pred.
    All error units follow y. Bias equals prediction minus observation.

    Args:
        y: Observed response, in the same row order as the predictors.
        pred: Predictions aligned positionally with the observed outcome.
        actual_levels: Optional actual trade amounts in levels for Gini.

    Returns:
        Error, bias, and optional ranking metrics.
    """
    mse = mean_squared_error(y, pred)
    result = {
        "r2": float(r2_score(y, pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y, pred)),
        "bias": float(np.mean(pred - y)),
    }
    if actual_levels is not None:
        result["normalized_gini"] = normalized_gini(actual_levels, pred)
    return result
