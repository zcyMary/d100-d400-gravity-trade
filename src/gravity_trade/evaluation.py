"""Compute held-out metrics and model interpretation tables."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.plotting import eda, plot_pdp, plot_predictions, response_checks
from gravity_trade.preprocessing import (
    CONTEXT,
    CORE,
    FEATURES,
    LINKS,
    MULTILATERAL,
    POLICIES,
)


def grouped_errors(combined: pd.DataFrame, out: Path, rng: np.random.Generator) -> None:
    """Save pair averages, subgroup errors and a paired bootstrap interval."""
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


def distance_ale(sample: pd.DataFrame, fitted: dict[str, Pipeline], out: Path) -> None:
    """Estimate centered first-order ALE using observed distance bins."""
    values = sample.log_dist.dropna()
    edges = np.unique(values.quantile(np.linspace(0, 1, 21)))
    observed = sample.loc[values.index].copy()
    observed["interval"] = pd.cut(values, edges, include_lowest=True, labels=False)
    ale: list[dict[str, Any]] = []
    for name, model in fitted.items():
        increments, counts = [], []
        for index, rows in observed.groupby("interval", observed=True):
            increments.append(
                np.mean(
                    model.predict(rows.assign(log_dist=edges[index + 1]))
                    - model.predict(rows.assign(log_dist=edges[index]))
                )
            )
            counts.append(len(rows))
        accumulated = np.cumsum(increments) - np.asarray(increments) / 2
        centered = accumulated - np.average(accumulated, weights=counts)
        ale.extend(
            {"model": name, "log_dist": x, "effect": v}
            for x, v in zip((edges[1:] + edges[:-1]) / 2, centered, strict=True)
        )
    pd.DataFrame(ale).to_csv(out / "ale_distance.csv", index=False)


def coefficients(fitted: dict[str, Pipeline], out: Path) -> None:
    """Export Gaussian coefficients in original units and boosted split gain."""
    linear_features = fitted["GLM"].named_steps["features"]
    linear_coefficients = fitted["GLM"].named_steps["estimator"].coef_.copy()
    numeric_slice = linear_features.output_indices_["numeric"]
    linear_coefficients[numeric_slice] /= (
        linear_features.named_transformers_["numeric"].named_steps["scale"].scale_
    )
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
    """Return mean observed and predicted values within prediction ventiles."""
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
    """Compute individual and block permutation losses on a fixed holdout sample."""
    individual = {}
    grouped = []
    for name, model in fitted.items():
        result = permutation_importance(
            model,
            sample[FEATURES],
            sample.log_trade,
            n_repeats=3,
            random_state=SEED,
            scoring="neg_mean_squared_error",
        )
        individual[name] = pd.Series(result.importances_mean, index=FEATURES)
        base = score(sample.log_trade, model.predict(sample))["mse"]
        blocks = (
            ("Core", CORE),
            ("Links", LINKS),
            ("Policy", POLICIES),
            ("Remoteness", MULTILATERAL),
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
    """Average model responses on a grid for the ranked predictive inputs."""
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
    """Save figures, calibration, importance, bootstrap, subgroup errors and PDP."""
    eda(data, out)
    estimates = {name: predictions[name] for name in fitted}
    plot_predictions(test.log_trade, estimates, out)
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
    # Both models learn the same fold-local mapping on the same final training pairs.
    sample = fitted["GLM"].named_steps["remoteness"].transform(raw_sample)
    predictors = {name: model[1:] for name, model in fitted.items()}
    importance = importance_tables(sample, predictors, out, rng)
    grid = dependence(sample, predictors, importance.head(5).index.to_list())
    grid.to_csv(out / "pdp.csv", index=False)
    plot_pdp(grid, out)
    coefficients(fitted, out)
    grouped_errors(combined, out, rng)
    distance_ale(sample, predictors, out)
    response_checks(out)


def score(y: pd.Series, pred: np.ndarray) -> dict[str, float]:
    """Return R², mean and root mean squared error, MAE and signed bias.

    y must give actual observations in the same positional order as pred.
    All error units follow y. Bias equals prediction minus observation.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mse = mean_squared_error(y, pred)
    return {
        "r2": float(r2_score(y, pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y, pred)),
        "bias": float(np.mean(pred - y)),
    }
