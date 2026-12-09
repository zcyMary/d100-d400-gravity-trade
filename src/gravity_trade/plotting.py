"""Publication and diagnostic plots for the gravity experiments."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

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
    # CEPII V202211 ships these codes in its Label_legal_new CSV files.
    "legal_new_o_1.0": "Exporter legal origin: French civil law",
    "legal_new_o_2.0": "Exporter legal origin: British common law",
    "legal_new_o_3.0": "Exporter legal origin: German civil law",
    "legal_new_o_4.0": "Exporter legal origin: Scandinavian law",
    "legal_new_o_5.0": "Exporter legal origin: Socialist law",
    "legal_new_d_1.0": "Importer legal origin: French civil law",
    "legal_new_d_2.0": "Importer legal origin: British common law",
    "legal_new_d_3.0": "Importer legal origin: German civil law",
    "legal_new_d_4.0": "Importer legal origin: Scandinavian law",
    "legal_new_d_5.0": "Importer legal origin: Socialist law",
    "rta_type_none": "Trade agreement type not recorded",
    "year": "Trade year",
    "gatt_o": "Exporter in GATT",
    "wto_o": "Exporter in WTO",
    "eu_o": "Exporter in EU",
    "gatt_d": "Importer in GATT",
    "wto_d": "Importer in WTO",
    "eu_d": "Importer in EU",
}


def label(feature: str) -> str:
    """Return a reader-facing feature label.

    Args:
        feature: Name of the single predictor being diagnosed.

    Returns:
        Human-readable axis label.
    """
    return LABELS.get(feature, feature.replace("_", " ").capitalize())


def eda(data: pd.DataFrame, out: Path) -> None:
    """Plot target distributions and binned gravity relationships.

    Args:
        data: Input observations in the format described above.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Plot remaining predictor missingness and the small-value trade tail.

    Args:
        data: Input observations in the format described above.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Plot observed against predicted log exports using a shared count scale.

    Args:
        actual: Observed values in row order.
        predictions: Predicted values indexed by estimator name.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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


def plot_pdp(grid: pd.DataFrame, out: Path, ice: pd.DataFrame | None = None) -> None:
    """Plot partial dependence on labeled predictors.

    Args:
        grid: Partial-dependence estimates on feature grids.
        out: Destination directory for generated tables or figures.
        ice: Optional individual response traces on those same grids.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.1), layout="constrained")

    for ax, (feature, rows) in zip(axes.flat, grid.groupby("feature", sort=False)):
        if ice is not None:
            for _, curve in ice.loc[ice.feature.eq(feature)].groupby("observation"):
                ax.plot(
                    curve.value,
                    curve.prediction,
                    linewidth=0.8,
                    alpha=0.22,
                    color=COLORS[1],
                )
        endpoints = rows.groupby("model")["mean"].last()
        for name, group in rows.groupby("model", sort=False):
            color = COLORS[1] if name == "LGBM" else COLORS[0]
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
                above = len(endpoints) == 1 or name == endpoints.idxmax()
                ax.annotate(
                    name,
                    (values.iloc[-1], group["mean"].iloc[-1]),
                    xytext=(0, 3 if above else -3),
                    textcoords="offset points",
                    fontsize=7,
                    color=color,
                    ha="right",
                    va="bottom" if above else "top",
                )
        if not numeric:
            ax.tick_params(axis="x", labelrotation=25)
        ax.set(xlabel=label(feature), ylabel="Mean predicted log exports")
    axes.flat[-1].axis("off")
    fig.savefig(out / "pdp.png", dpi=180)
    plt.close(fig)


def response_checks(out: Path) -> None:
    """Draw calibration and local distance effects from saved diagnostic tables.

    Args:
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
        calibration_ax.plot(bins.prediction, bins.actual, marker=".", color=color)
        label_point = bins.iloc[
            round((len(bins) - 1) * (0.73 if model == "GLM" else 0.84))
        ]
        calibration_ax.annotate(
            model,
            (label_point.prediction, label_point.actual),
            textcoords="offset points",
            xytext=(-4, 8 if model == "GLM" else -11),
            fontsize=8,
            color=color,
            ha="right",
        )
        distance_ax.plot(effects.log_dist, effects.effect, marker=".", color=color)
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
    """Show raw missingness by year, with start-up reporting gaps visible.

    Args:
        coverage: Matrix of missing percentages with variables in rows and years in
            columns.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Plot count losses at each filter and the remaining model sample.

    Args:
        audit: Sequential sample counts recorded at cleaning stages.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Plot reciprocal observations and two same-direction mirror reports.

    Args:
        pairs: Pair-years with both positive trade directions observed.
        mirrors: Positive BACI and importer/exporter Comtrade amounts in logs.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    from gravity_trade.config import SEED

    def panel(ax: Axes, x: pd.Series, y: pd.Series, xlabel: str, ylabel: str) -> None:
        """Execute the panel step.

        Args:
            ax: Matplotlib axis receiving the chart.
            x: Values on the horizontal axis.
            y: Observed response, in the same row order as the predictors.
            xlabel: Horizontal-axis label.
            ylabel: Vertical-axis label.

        Returns:
            None.
        """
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
    """Plot descriptive mean log-trade contrasts for binaries and RTA categories.

    Args:
        binary: Binary contrasts and subgroup counts.
        rta: Agreement-type contrasts and category counts.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Visualize correlations among paired size and geographic inputs.

    Args:
        matrix: Pairwise feature correlations.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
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
    """Plot centered local model responses for exporter and importer remoteness.

    Args:
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    effects = pd.read_csv(out / "ale_remoteness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, feature in zip(axes, ("remoteness_o", "remoteness_d"), strict=True):
        frame = effects.loc[effects.feature.eq(feature)]
        for name, curve in frame.groupby("model", sort=False):
            color = COLORS[1] if name == "LGBM" else COLORS[0]
            ax.plot(curve.value, curve.effect, ".-", color=color)
            endpoint = curve.iloc[-1]
            ax.annotate(
                name,
                (endpoint.value, endpoint.effect),
                fontsize=8,
                color=color,
                textcoords="offset points",
                xytext=(-1, 7 if name == "GLM" else -11),
                ha="right",
            )
        ax.axhline(0, color="#667780", linewidth=0.8)
        ax.set(xlabel=label(feature), ylabel="Centered effect on log exports")
    fig.suptitle("Local model responses to exporter and importer remoteness")
    fig.savefig(out / "remoteness_ale.png", dpi=180)
    plt.close(fig)


def plot_lorenz(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], gini: dict[str, float], out: Path
) -> None:
    """Plot concentration curves ranking held-out positive trade by predictions.

    Args:
        curves: Cumulative population and trade coordinates indexed by ranker.
        gini: Normalized Gini values indexed by ranker.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#76848c", linewidth=1)
    ax.annotate(
        f"Random · Gini {gini['Random']:.3f}",
        (0.64, 0.64),
        xytext=(0, 7),
        textcoords="offset points",
    )
    inset = ax.inset_axes((0.12, 0.55, 0.46, 0.40))
    for i, (name, (x, y)) in enumerate(curves.items()):
        color = (*COLORS, "#6D5597", "#383636")[i]
        ax.plot(x, y, color=color)
        inset.plot(x, y, color=color, linewidth=1.2)
        xx = (0.95, 0.94, 0.93, 0.92)[i]
        yy = np.interp(xx, x, y)
        ax.annotate(
            f"{name} · Gini {gini[name]:.3f}",
            xy=(xx, yy),
            xytext=(0.39, 0.37 - i * 0.065),
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65},
        )
    ax.set(
        xlabel="Cumulative share of observations (lowest rank first)",
        ylabel="Cumulative share of observed trade",
        title="Trade concentration by model ranking",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    inset.set(
        xlim=(0.90, 0.99),
        ylim=(0, 0.25),
        xticks=[0.90, 0.94, 0.98],
        yticks=[0, 0.10, 0.20],
    )
    inset.tick_params(labelsize=7, length=2)
    inset.set_title("Zoom on the highest ranks", fontsize=8, pad=3)
    ax.add_patch(
        Rectangle((0.90, 0), 0.09, 0.25, fill=False, edgecolor="#76848c", alpha=0.5)
    )
    fig.savefig(out / "lorenz.png", dpi=180)
    plt.close(fig)


def plot_shap(
    values: np.ndarray, inputs: np.ndarray, names: list[str], out: Path
) -> None:
    """Draw a native LightGBM TreeSHAP beeswarm for the largest contributors.

    Args:
        values: TreeSHAP contributions in observation-by-feature order.
        inputs: Transformed input values aligned with the contributions.
        names: Encoded feature names in column order.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    order = np.argsort(np.abs(values).mean(axis=0))[-12:]
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scatter = None
    for y, feature in enumerate(order):
        contribution = values[:, feature]
        ranks = pd.Series(inputs[:, feature]).rank(pct=True).to_numpy()
        lo, hi = contribution.min(), contribution.max()
        bins = np.floor((contribution - lo) / max(hi - lo, 1e-12) * 22)
        offsets = np.zeros(len(contribution))
        for group in np.unique(bins):
            subset = np.flatnonzero(bins == group)
            offsets[rng.permutation(subset)] = (
                np.linspace(-0.27, 0.27, len(subset)) if len(subset) > 1 else 0
            )
        scatter = ax.scatter(
            contribution,
            y + offsets,
            c=ranks,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=9,
            alpha=0.7,
            edgecolors="none",
        )
    ax.set_yticks(
        range(len(order)), [label(names[i].split("__", 1)[-1]) for i in order]
    )
    ax.axvline(0, color="#76848c", linewidth=1)
    ax.set(
        xlabel="TreeSHAP contribution to predicted log exports",
        title="Local predictors of LightGBM trade estimates",
    )
    if scatter is not None:
        fig.colorbar(scatter, ax=ax, label="Input value percentile")
    fig.savefig(out / "shap_beeswarm.png", dpi=180)
    plt.close(fig)


def plot_learning_curve(trace: pd.DataFrame, markers: pd.DataFrame, out: Path) -> None:
    """Plot both losses and the stopping thresholds on the replayed fold.

    Args:
        trace: Iteration-wise fit and validation losses.
        markers: Early-stopping decisions replayed from the loss trace.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    for color, column, title in zip(
        COLORS,
        ("train_mse", "validation_mse"),
        ("Fit rows", "Stopping validation"),
        strict=True,
    ):
        full.plot(trace.iteration, trace[column], color=color, linewidth=1.5)
        endpoint = trace.iloc[-1]
        full.annotate(
            title,
            (endpoint.iteration, endpoint[column]),
            textcoords="offset points",
            xytext=(-4, 6),
            ha="right",
            color=color,
            fontsize=8,
        )
    full.set(
        xlabel="Boosting iteration",
        ylabel="Log-trade MSE",
        title="Full training and validation losses",
    )
    begin = max(1, int(markers.stopping_iteration.min()) - 250)
    late = trace.loc[trace.iteration.ge(begin)]
    zoom.plot(late.iteration, late.validation_mse, color=COLORS[1], linewidth=1.6)
    cap = int(trace.iteration.iloc[-1])
    for i, marker in enumerate(markers.itertuples()):
        position = int(marker.stopping_iteration)
        event = "cap at" if position == cap else "stop at"
        align_right = position - begin > (cap - begin) * 0.30
        color = "#52636c" if i else "#77443a"
        zoom.axvline(position, color=color, linestyle=":" if i else "--", linewidth=1)
        zoom.annotate(
            f"Δ={float(marker.min_delta):g} · {event} {position:,}",
            (position, 0.93 - 0.08 * i),
            xycoords=zoom.get_xaxis_transform(),
            xytext=(-5 if align_right else 5, 0),
            textcoords="offset points",
            fontsize=8,
            ha="right" if align_right else "left",
            va="top",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    zoom.set(
        xlabel="Boosting iteration",
        ylabel="Validation log-trade MSE",
        title="Validation loss after each stopping decision",
    )
    zoom.margins(y=0.23)
    fig.savefig(out / "learning_curve.png", dpi=180)
    plt.close(fig)


def plot_conditioned_distance(summary: pd.DataFrame, out: Path) -> None:
    """Draw the pooled and GDP-conditional distance relationships.

    Args:
        summary: Binned means and sample sizes for the plotted training groups.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    labels = ("Pooled", "Low GDP product", "Middle GDP product", "High GDP product")
    for title, color in zip(labels, ("#242f36", *COLORS, "#7564a4"), strict=True):
        values = summary.loc[summary.gdp_group.eq(title)].sort_values("distance_km")
        ax.plot(
            values.distance_km,
            values["mean"],
            ".-",
            color=color,
            linewidth=2 if title == "Pooled" else 1.2,
        )
        last = values.iloc[-1]
        ax.annotate(
            title,
            (last.distance_km, last["mean"]),
            fontsize=8,
            color=color,
            textcoords="offset points",
            xytext=(5, 1),
        )
    ax.axvspan(8500, 10000, color="#70868f", alpha=0.13)
    ax.set(
        xlabel="Distance (km) · common training bins",
        ylabel="Mean log exports",
        title="Distance and exports within lagged GDP-product tertiles",
    )
    ax.margins(x=0.13)
    ax.set_xlim(left=0, right=summary.distance_km.max() * 1.18)
    fig.savefig(out / "distance_by_gdp.png", dpi=180)
    plt.close(fig)


def plot_annual_composition(annual: pd.DataFrame, out: Path) -> None:
    """Draw changes in sample coverage and log exports.

    Args:
        annual: Year-indexed counts and log-trade means.
        out: Destination directory for the plot.

    Returns:
        None.
    """
    fig, (rows, pairs, trade) = plt.subplots(
        3, 1, sharex=True, figsize=(9, 7), layout="constrained"
    )
    for ax, column, title in (
        (rows, "observations", "Directed trade observations"),
        (pairs, "pairs", "Undirected country pairs"),
    ):
        ax.plot(
            annual.index, annual[column], color=COLORS[0], marker=".", linewidth=1.5
        )
        ax.set_ylabel(title)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    for column, title, color in (
        ("mean_log_trade", "All observations", "#242f36"),
        ("previously_observed_mean", "Pair seen earlier", COLORS[0]),
        ("first_observed_mean", "Pair first seen in this year", COLORS[1]),
    ):
        series = annual[column].dropna()
        trade.plot(series.index, series, color=color, marker=".", linewidth=1.4)
        trade.annotate(
            title,
            (series.index[-1], series.iloc[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            color=color,
            fontsize=8,
            va="center"
            if column == "first_observed_mean"
            else ("bottom" if column == "previously_observed_mean" else "top"),
        )
    trade.set(xlabel="Trade year", ylabel="Mean log exports", xlim=(1995.5, 2026))
    trade.set_xticks([1996, 2000, 2005, 2010, 2015, 2020])
    fig.suptitle("Pairs first observed after 1996 tend to trade less", fontsize=13)
    fig.savefig(out / "annual_composition.png", dpi=180)
    plt.close(fig)


def plot_feature_outliers(data: pd.DataFrame, features: list[str], out: Path) -> None:
    """Show logged predictor distributions with their full observed ranges.

    Args:
        data: Cleaned observations with logged gravity features.
        features: Columns to plot.
        out: Destination directory for the plot.

    Returns:
        None.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained")
    for ax, feature in zip(axes.flat, features, strict=False):
        values = data[feature].dropna()
        ax.hist(values, bins=50, color=COLORS[0])
        for quantile in values.quantile([0.01, 0.99]):
            ax.axvline(quantile, color=COLORS[1], linewidth=1, linestyle="--")
        ax.set(xlabel=label(feature), ylabel="Rows")
        ax.ticklabel_format(axis="y", style="plain")
    for ax in list(axes.flat)[len(features) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Logged size and distance distributions · dashed lines at the 1st and 99th percentiles"
    )
    fig.savefig(out / "feature_outliers.png", dpi=180)
    plt.close(fig)
