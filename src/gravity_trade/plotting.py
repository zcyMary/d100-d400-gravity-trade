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
    "fta_wto": "WTO-recorded trade agreement",
    "year": "Trade year",
    "gatt_o": "Exporter in GATT",
    "wto_o": "Exporter in WTO",
    "eu_o": "Exporter in EU",
    "gatt_d": "Importer in GATT",
    "wto_d": "Importer in WTO",
    "eu_d": "Importer in EU",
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
        title="Exports span many orders of magnitude",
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
    axes[0, 1].set_title("Log exports cluster near the median")
    fig.savefig(out / "eda.png", dpi=180)
    plt.close(fig)
    pd.Series(slopes, name="univariate_slope").to_csv(out / "eda_slopes.csv")
    data.groupby("year").size().rename("rows").to_csv(out / "coverage.csv")
    data_quality(data, out)


def data_quality(data: pd.DataFrame, out: Path) -> None:
    """Plot remaining predictor missingness and the small-value trade tail."""
    missing = data.drop(columns=["tradeflow_baci", "log_trade"]).isna().mean() * 100
    missing = missing.loc[missing.ge(0.05)].nlargest(12).sort_values()
    tiny = 100 * data.tradeflow_baci.lt(1).mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    bars = left.barh([label(name) for name in missing.index], missing, color=COLORS[0])
    left.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=8)
    left.set(
        xlabel="Missing observations (%)",
        title="Political and historical covariate gaps",
        xlim=(0, max(missing.max(), 1) * 1.23) if len(missing) else (0, 1),
    )
    counts = data.tradeflow_baci.groupby(
        pd.cut(
            data.tradeflow_baci,
            bins=[0, 0.1, 1, 10, np.inf],
            right=False,
            labels=["Under $100", r"\$100–\$999", r"\$1,000–\$9,999", "$10,000+"],
        ),
        observed=False,
    ).size()
    shares = counts / len(data) * 100
    bands = right.barh(
        shares.index.astype(str), shares, color=[COLORS[1]] * 2 + [COLORS[0]] * 2
    )
    right.bar_label(bands, fmt="%.2f%%", padding=4, fontsize=8)
    right.invert_yaxis()
    right.set(
        xlabel="Share of positive trade observations (%)",
        title=f"{tiny:.1f}% of recorded flows are under $1,000",
        xlim=(0, 105),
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


def missingness_heatmap(coverage: pd.DataFrame, out: Path) -> None:
    """Show raw missingness by year, with start-up reporting gaps visible."""
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    color = ax.imshow(coverage, aspect="auto", vmin=0, vmax=100, cmap="cividis")
    ax.set_xticks(range(0, len(coverage.columns), 3), coverage.columns[::3])
    names = {"tradeflow_baci": "BACI trade", "gdp_o": "Exporter GDP"}
    measures = {"cost": "cost", "proc": "procedures", "time": "time"}
    for field, name in measures.items():
        for side, country in (("o", "Exporter"), ("d", "Importer")):
            names[f"entry_{field}_{side}"] = f"{country} start-up {name}"
    ax.set_yticks(
        range(len(coverage)), [names.get(key, label(key)) for key in coverage.index]
    )
    ax.set(
        xlabel="Trade year",
        title="Business start-up measures have limited year coverage",
    )
    fig.colorbar(color, ax=ax, label="Missing observations (%)")
    fig.savefig(out / "missingness_year.png", dpi=180)
    plt.close(fig)


def cleaning_waterfall(audit: pd.Series, out: Path) -> None:
    """Plot count losses at each filter and the remaining model sample."""
    labels = [
        "Input years",
        "Existing cross-border",
        "Target years",
        "Positive BACI",
        "Positive lagged GDP",
        "Final sample",
    ]
    totals = audit.to_numpy(dtype=int)
    kept = [totals[0], *(-np.diff(totals)), totals[-1]]
    bottoms = [0, *totals[1:], 0]
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    ax.bar(
        labels,
        np.array(kept) / 1e6,
        bottom=np.array(bottoms) / 1e6,
        color=[COLORS[0], *([COLORS[1]] * 4), COLORS[0]],
    )
    for i, (height, bottom) in enumerate(zip(kept, bottoms, strict=True)):
        ax.text(
            i,
            (height + bottom) / 1e6 + 0.035,
            f"{'-' if 0 < i < 5 else ''}{height:,}",
            ha="center",
            fontsize=9,
        )
    ax.set(
        ylim=(0, totals[0] / 1e6 * 1.13),
        ylabel="Rows (millions)",
        title=f"Filtering leaves {totals[-1]:,} observed positive bilateral flows",
    )
    ax.tick_params(axis="x", labelrotation=12)
    fig.savefig(out / "cleaning_waterfall.png", dpi=180)
    plt.close(fig)


def trade_scatter(pairs: pd.DataFrame, mirrors: pd.DataFrame, out: Path) -> None:
    """Plot reciprocal observations and two same-direction mirror reports."""
    from gravity_trade.config import SEED

    def panel(ax, x: pd.Series, y: pd.Series, xlabel: str, ylabel: str) -> None:
        observations = pd.concat([x, y], axis=1).dropna()
        shown = observations.sample(min(12000, len(observations)), random_state=SEED)
        lo, hi = observations.min().min(), observations.max().max()
        ax.scatter(
            shown.iloc[:, 0],
            shown.iloc[:, 1],
            s=4,
            alpha=0.16,
            color=COLORS[0],
            rasterized=True,
        )
        ax.plot([lo, hi], [lo, hi], "--", linewidth=1, color=COLORS[1])
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            title=f"Pearson r = {observations.corr().iloc[0, 1]:.3f} · {len(observations):,} matched rows",
        )

    fig, ax = plt.subplots(figsize=(6.5, 5.2), layout="constrained")
    panel(
        ax,
        pairs.a_to_b,
        pairs.b_to_a,
        "A → B, log BACI exports",
        "B → A, log BACI exports",
    )
    subtitle = ax.get_title()
    ax.set_title("")
    ax.set_title(
        "Opposite-direction trade is correlated within pair-years",
        loc="left",
        fontsize=12,
        pad=25,
    )
    ax.text(
        0,
        1.016,
        subtitle,
        transform=ax.transAxes,
        fontsize=9,
        color="#4b6670",
        ha="left",
        va="bottom",
    )
    fig.savefig(out / "reciprocal_trade.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, side, name in zip(axes, ("o", "d"), ("Exporter", "Importer"), strict=True):
        panel(
            ax,
            mirrors[f"tradeflow_comtrade_{side}"],
            mirrors.tradeflow_baci,
            f"{name}-reported Comtrade, log",
            "BACI exports, log",
        )
    fig.suptitle("Contemporary declarations closely track the prediction target")
    fig.savefig(out / "mirror_trade.png", dpi=180)
    plt.close(fig)


def category_plot(binary: pd.DataFrame, rta: pd.DataFrame, out: Path) -> None:
    """Plot descriptive mean log-trade contrasts for binaries and RTA categories."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.8), layout="constrained")
    ordered = binary.sort_values("contrast")
    bars = left.barh(
        [label(name) for name in ordered.feature], ordered.contrast, color=COLORS[0]
    )
    left.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    left.set(
        xlabel="Mean log trade, yes minus no",
        title="Binary trade and country indicators",
    )
    category_labels = [
        f"{name} (n={int(size):,})" for name, size in rta["size"].items()
    ]
    bars = right.barh(category_labels, rta.contrast, color=COLORS[1])
    right.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    right.set(xlabel="Mean log trade relative to no agreement", title="Agreement type")
    for ax in (left, right):
        ax.axvline(0, color="#667780", linewidth=0.8)
        ax.margins(x=0.2)
    fig.suptitle("Mean exports differ across trade links and agreement types")
    fig.savefig(out / "category_effects.png", dpi=180)
    plt.close(fig)


def feature_correlation(matrix: pd.DataFrame, out: Path) -> None:
    """Visualize correlations among paired size and geographic inputs."""
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    color = ax.imshow(matrix, cmap="RdBu", vmin=-1, vmax=1)
    names = [label(name).replace(", weighted log km", "") for name in matrix.columns]
    indices = range(len(names))
    ax.set_xticks(indices, names, rotation=35, ha="right")
    ax.set_yticks(indices, names)
    for i, row in enumerate(matrix.to_numpy()):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.55 else "black",
            )
    ax.set_title("GDP and population share more variation than distance and remoteness")
    fig.colorbar(color, ax=ax, label="Pearson correlation")
    fig.savefig(out / "feature_correlation.png", dpi=180)
    plt.close(fig)


def plot_remoteness_ale(out: Path) -> None:
    """Plot centered local model responses for exporter and importer remoteness."""
    effects = pd.read_csv(out / "ale_remoteness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, feature in zip(axes, ("remoteness_o", "remoteness_d"), strict=True):
        frame = effects.loc[effects.feature.eq(feature)]
        for color, (name, curve) in zip(COLORS, frame.groupby("model", sort=False)):
            ax.plot(curve.value, curve.effect, ".-", color=color, label=name)
        ax.axhline(0, color="#667780", linewidth=0.8)
        ax.set(xlabel=label(feature), ylabel="Centered effect on log exports")
    axes[0].legend()
    fig.suptitle("Local model responses to exporter and importer remoteness")
    fig.savefig(out / "remoteness_ale.png", dpi=180)
    plt.close(fig)
