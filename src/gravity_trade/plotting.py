"""Publication and diagnostic plots for the gravity experiments."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from gravity_trade.preprocessing import CORE

matplotlib.use("Agg")
COLORS = ["#156477", "#C45D38"]
LABELS = {
    "log_gdp_o_lag": "Exporter GDP, log, t−1",
    "log_gdp_d_lag": "Importer GDP, log, t−1",
    "log_pop_o_lag": "Exporter population, log, t−1",
    "log_pop_d_lag": "Importer population, log, t−1",
    "log_dist": "Bilateral distance, log km",
    "remoteness_o": "Exporter remoteness, weighted log km",
    "remoteness_d": "Importer remoteness, weighted log km",
    "diplo_disagreement": "UN voting disagreement",
    "comrelig": "Common religion",
    "comlang_off": "Common official language",
    "contig": "Shared border",
    "col45": "Colonial relationship after 1945",
    "comcol": "Common colonizer",
    "comlang_ethno": "Shared ethnolinguistic language",
    "sibling_ever": "Shared polity in the past",
    "col_dep_ever": "Past colonial dependency",
    "comleg_posttrans": "Common legal origin after transition",
    "fta_wto": "WTO-notified free trade agreement",
    "year": "Trade year",
}


def label(feature: str) -> str:
    """Return a reader-facing feature label."""
    return LABELS.get(feature, feature.replace("_", " ").capitalize())


def eda(data: pd.DataFrame, out: Path) -> None:
    """Plot target distributions and binned gravity relationships."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    levels = data.tradeflow_baci / 1000
    edges = np.geomspace(levels.min(), levels.max(), 51)
    axes[0, 0].hist(levels, bins=edges, color=COLORS[0])
    axes[0, 0].set(
        xscale="log",
        xlabel="BACI exports, USD millions (log axis)",
        ylabel="Rows per logarithmic bin",
        title="Recorded export values span many orders of magnitude",
    )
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
    change = 100 * np.expm1(slopes["Log distance (km)"] * np.log(2))
    axes[1, 0].set_title(
        f"Double the distance, {abs(change):.0f}% less trade (bivariate)"
        if change < 0
        else f"Double the distance, {change:.0f}% more trade (bivariate)"
    )
    axes[1, 1].set_title("Larger economies trade more")
    axes[0, 1].set_title("Log exports cluster around the middle of the range")
    fig.savefig(out / "eda.png", dpi=180)
    plt.close(fig)
    pd.Series(slopes, name="univariate_slope").to_csv(out / "eda_slopes.csv")
    data.groupby("year").size().rename("rows").to_csv(out / "coverage.csv")
    data_quality(data, out)


def data_quality(data: pd.DataFrame, out: Path) -> None:
    """Plot remaining predictor missingness and extreme log export values."""
    missing = data.drop(columns=["tradeflow_baci", "log_trade"]).isna().mean()
    missing = 100 * missing.loc[missing.gt(0)].nlargest(12).sort_values()
    values = data.log_trade.dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outside = 100 * ((values < low) | (values > high)).mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    left.barh(
        [label(name) for name in missing.index], missing.to_numpy(), color=COLORS[0]
    )
    left.set(
        xlabel="Missing observations (%)",
        title="Political and historical covariate gaps",
    )
    right.hist(values, bins=60, color=COLORS[0])
    for bound in (low, high):
        right.axvline(bound, color=COLORS[1], linestyle="--")
    right.set(
        xlabel="Natural log of BACI exports",
        ylabel="Rows",
        title=f"{outside:.2f}% fall outside the 1.5×IQR fences",
    )
    fig.savefig(out / "data_quality.png", dpi=180)
    plt.close(fig)


def plot_predictions(
    actual: pd.Series, predictions: dict[str, np.ndarray], out: Path
) -> None:
    """Plot observed against predicted log exports using a shared count scale."""
    lo = min(float(actual.min()), *(float(pred.min()) for pred in predictions.values()))
    hi = max(float(actual.max()), *(float(pred.max()) for pred in predictions.values()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    hexes = []
    for ax, (name, pred) in zip(axes, predictions.items(), strict=True):
        artist = ax.hexbin(
            actual, pred, gridsize=55, mincnt=1, cmap="viridis", extent=(lo, hi, lo, hi)
        )
        hexes.append(artist)
        ax.plot([lo, hi], [lo, hi], "--", color=COLORS[1], linewidth=1)
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            title=name,
            xlabel="Observed log exports",
            ylabel="Predicted log exports",
        )
    maximum = max(float(artist.get_array().max()) for artist in hexes)
    norm = LogNorm(vmin=1, vmax=max(maximum, 2))
    for artist in hexes:
        artist.set_norm(norm)
    fig.colorbar(hexes[-1], ax=axes, label="Observations per hexagon")
    errors = {
        name: float(np.sqrt(np.mean((pred - actual.to_numpy()) ** 2)))
        for name, pred in predictions.items()
    }
    winner = min(errors, key=lambda name: errors[name])
    fig.suptitle(f"{winner} gives the lowest held-out log RMSE ({errors[winner]:.2f})")
    fig.savefig(out / "predicted_actual.png", dpi=180)
    plt.close(fig)


def plot_pdp(grid: pd.DataFrame, out: Path) -> None:
    """Plot partial dependence on labeled predictors."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.1), layout="constrained")

    for ax, (feature, rows) in zip(axes.flat, grid.groupby("feature", sort=False)):
        for color, (name, group) in zip(
            COLORS, rows.groupby("model", sort=False), strict=True
        ):
            values = pd.to_numeric(group.value, errors="coerce")
            numeric = values.notna().all()
            ax.plot(
                values if numeric else group.value,
                group["mean"],
                marker=".",
                color=color,
                linestyle="-" if numeric else "none",
            )
            if numeric:
                ax.annotate(
                    name,
                    (values.iloc[-1], group["mean"].iloc[-1]),
                    fontsize=7,
                    color=color,
                    ha="right",
                    va="bottom",
                )
        if not numeric:
            ax.tick_params(axis="x", labelrotation=25)
        ax.set(xlabel=label(feature), ylabel="Mean predicted log exports")
    axes.flat[-1].axis("off")
    fig.savefig(out / "pdp.png", dpi=180)
    plt.close(fig)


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
    for color, (model, effects) in zip(
        COLORS, ale.groupby("model", sort=False), strict=True
    ):
        distance_ax.annotate(
            model,
            (effects.log_dist.iloc[0], effects.effect.iloc[0]),
            color=color,
            fontsize=8,
            xytext=(4, 2),
            textcoords="offset points",
        )
    fig.savefig(out / "response_checks.png", dpi=180)
    plt.close(fig)
