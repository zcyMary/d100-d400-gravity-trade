"""Holdout diagnostics and figures for reproducible reporting."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from gravity_trade.models import SEED
from gravity_trade.preprocessing import (
    CONTEXT,
    CORE,
    FEATURES,
    LINKS,
    MULTILATERAL,
    POLICIES,
)

COLORS = ["#156477", "#C45D38"]


def eda(data: pd.DataFrame, out: Path) -> None:
    """Plot target distributions and binned gravity relationships."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    limit = data.tradeflow_baci.quantile(0.99)
    axes[0, 0].hist(
        data.tradeflow_baci.clip(upper=limit) / 1e6, bins=50, color=COLORS[0]
    )
    axes[0, 0].set(xlabel="BACI exports, USD billions (top 1% clipped)", ylabel="Rows")
    axes[0, 1].hist(data.log_trade, bins=60, color=COLORS[0])
    axes[0, 1].set(xlabel="Natural log of BACI exports", ylabel="Rows")
    slopes = {}
    for ax, x, label in (
        (axes[1, 0], data.log_dist, "Log distance (km)"),
        (axes[1, 1], data[CORE[:2]].sum(axis=1), "Log product of lagged GDPs"),
    ):
        valid = pd.DataFrame({"x": x, "y": data.log_trade}).dropna()
        bins = valid.groupby(
            pd.qcut(valid.x, 25, duplicates="drop"), observed=True
        ).mean()
        ax.scatter(bins.x, bins.y, s=18, color=COLORS[1])
        ax.set(xlabel=label, ylabel="Mean log exports")
        slopes[label] = np.polyfit(valid.x, valid.y, 1)[0]
    fig.savefig(out / "eda.png", dpi=180)
    plt.close(fig)
    pd.Series(slopes, name="univariate_slope").to_csv(out / "eda_slopes.csv")
    data.groupby("year").size().rename("rows").to_csv(out / "coverage.csv")


def diagnostics(
    data: pd.DataFrame,
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    fitted: dict[str, Pipeline],
    out: Path,
) -> None:
    """Save paired metrics, calibration, importance and marginal response curves."""
    eda(data, out)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    combined = pd.DataFrame(
        {
            "pair": test.pair_id,
            "year": test.year,
            "distance": test.log_dist,
            "gdp": test.log_gdp_o_lag,
            "actual": test.log_trade,
        }
    )
    sample = test.sample(min(len(test), 8000), random_state=SEED)
    importance = {}
    group_records, calibration = [], []
    rng = np.random.default_rng(SEED)
    for ax, (name, model) in zip(axes, fitted.items(), strict=True):
        pred = predictions[name]
        combined[name] = pred
        ax.hexbin(
            test.log_trade, pred, gridsize=54, bins="log", mincnt=1, cmap="viridis"
        )
        ax.plot([-7, 20], [-7, 20], "--", lw=1, color="#C45D38")
        ax.set(
            xlim=(-7, 20),
            ylim=(-7, 20),
            xlabel="Observed log exports",
            ylabel="Predicted log exports",
            title=name,
        )
        bins = pd.DataFrame({"actual": test.log_trade.to_numpy(), "prediction": pred})
        bins["bin"] = pd.qcut(pred, 20, duplicates="drop", labels=False)
        calibration.append(bins.groupby("bin").mean().assign(model=name))
        result = permutation_importance(
            model,
            sample,
            sample.log_trade,
            n_repeats=3,
            random_state=SEED,
            scoring="neg_mean_squared_error",
        )
        importance[name] = pd.Series(result.importances_mean, index=sample.columns)
        base = np.mean((model.predict(sample) - sample.log_trade) ** 2)
        for group, columns in (
            ("Core", CORE),
            ("Links", LINKS),
            ("Policy", POLICIES),
            ("Country", MULTILATERAL),
            ("Context", CONTEXT),
        ):
            repeat = []
            for _ in range(3):
                shuffled = sample.copy()
                shuffled[columns] = (
                    sample[columns].iloc[rng.permutation(len(sample))].to_numpy()
                )
                repeat.append(
                    np.mean((model.predict(shuffled) - sample.log_trade) ** 2) - base
                )
            group_records.append(
                {"model": name, "block": group, "delta_mse": np.mean(repeat)}
            )
    fig.savefig(out / "predicted_actual.png", dpi=180)
    plt.close(fig)
    cal = pd.concat(calibration)
    cal.to_csv(out / "calibration.csv")
    pd.DataFrame(group_records).to_csv(out / "block_importance.csv", index=False)
    importance_frame = (
        pd.DataFrame(importance).loc[FEATURES].sort_values("LGBM", ascending=False)
    )
    importance_frame.to_csv(out / "importance.csv")
    top = importance_frame.head(5).index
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

    pdp_sample = sample.iloc[:2500].copy()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.1), layout="constrained")
    records = []
    for ax, feature in zip(axes.flat, top):
        is_numeric = pd.api.types.is_numeric_dtype(pdp_sample[feature])
        if is_numeric:
            values = np.unique(
                pdp_sample[feature].dropna().quantile(np.linspace(0.05, 0.95, 16))
            )
        else:
            values = pdp_sample[feature].value_counts().head(8).index
        for color, (name, model) in zip(COLORS, fitted.items(), strict=True):
            response = [
                model.predict(pdp_sample.assign(**{feature: value})).mean()
                for value in values
            ]
            ax.plot(
                values,
                response,
                marker=".",
                color=color,
                label=name,
                linestyle="-" if is_numeric else "none",
            )
            records.extend(
                {"feature": feature, "value": value, "model": name, "mean": mean}
                for value, mean in zip(values, response, strict=True)
            )
        ax.set(xlabel=feature, ylabel="Mean predicted log exports")
        if ax is axes.flat[0]:
            ax.legend()
    axes.flat[-1].axis("off")
    fig.savefig(out / "pdp.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(records).to_csv(out / "pdp.csv", index=False)
    combined["distance_bin"] = pd.qcut(combined.distance, 5, duplicates="drop")
    combined["exporter_gdp_bin"] = pd.qcut(combined.gdp, 5, duplicates="drop")
    for name in fitted:
        combined[f"{name}_sqerr"] = (combined[name] - combined.actual) ** 2
    errors = ["GLM_sqerr", "LGBM_sqerr"]
    by_pair = combined.groupby("pair")[["actual", *fitted]].mean()
    by_pair.to_csv(out / "pair_means.csv")
    for grouping in (["year"], ["distance_bin", "exporter_gdp_bin"]):
        combined.groupby(grouping, observed=True)[errors].agg(["size", "mean"]).to_csv(
            out / f"errors_{grouping[0]}.csv"
        )
    combined["difference"] = combined.GLM_sqerr - combined.LGBM_sqerr
    clusters = combined.groupby("pair").difference.agg(["sum", "size"]).to_numpy()
    draws = []
    for _ in range(1000):
        picked = clusters[rng.integers(len(clusters), size=len(clusters))]
        draws.append(picked[:, 0].sum() / picked[:, 1].sum())
    pd.Series(
        {
            "delta_mse": combined.difference.mean(),
            "lo_95": np.quantile(draws, 0.025),
            "hi_95": np.quantile(draws, 0.975),
        }
    ).to_csv(out / "bootstrap.csv", header=["value"])

    # First-order ALE for distance uses only observed covariate neighborhoods.
    values = sample.log_dist.dropna()
    edges = np.unique(values.quantile(np.linspace(0, 1, 21)))
    observed = sample.loc[values.index].copy()
    observed["interval"] = pd.cut(values, edges, include_lowest=True, labels=False)
    ale = []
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
    response_checks(out)


def response_checks(out: Path) -> None:
    """Draw calibration and local distance effects from saved diagnostic tables."""
    calibration = pd.read_csv(out / "calibration.csv")
    ale = pd.read_csv(out / "ale_distance.csv")
    fig, (calibration_ax, distance_ax) = plt.subplots(
        1, 2, figsize=(9, 3.35), layout="constrained"
    )
    bounds = (
        calibration[["actual", "prediction"]].min().min(),
        calibration[["actual", "prediction"]].max().max(),
    )
    calibration_ax.plot(bounds, bounds, "--", color="#667780", linewidth=1)
    for color, model in zip(COLORS, ("GLM", "LGBM"), strict=True):
        bins = calibration.loc[calibration.model.eq(model)]
        effects = ale.loc[ale.model.eq(model)]
        calibration_ax.plot(
            bins.prediction, bins.actual, marker=".", color=color, label=model
        )
        distance_ax.plot(
            effects.log_dist, effects.effect, marker=".", color=color, label=model
        )
    calibration_ax.set(
        xlabel="Mean predicted log exports",
        ylabel="Mean observed log exports",
        title="Calibration by prediction ventile",
    )
    distance_ax.axhline(0, color="#667780", linewidth=1, linestyle="--")
    distance_ax.set(
        xlabel="Log distance (km)",
        ylabel="Centered local effect",
        title="Accumulated local effect of distance",
    )
    distance_ax.legend()
    fig.savefig(out / "response_checks.png", dpi=180)
    plt.close(fig)
