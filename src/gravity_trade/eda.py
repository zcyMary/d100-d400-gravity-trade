"""Exploratory tables from raw and prepared CEPII observations."""

import numpy as np
import pandas as pd

from gravity_trade.data import BUSINESS_COLUMNS, GEOGRAPHY, MIRROR_COLUMNS, SIDES

BINARY = (
    *GEOGRAPHY,
    "fta_wto",
    *(f"{indicator}_{side}" for side in SIDES for indicator in ("gatt", "wto", "eu")),
)
RTA_LABELS = {
    "none": "No agreement",
    "unrecorded": "Agreement type unrecorded",
    "unknown": "Agreement status unrecorded",
    "1": "Customs union",
    "2": "Customs union + economic integration",
    "3": "Economic integration",
    "4": "Free trade agreement",
    "5": "Free trade + economic integration",
    "7": "Partial scope + economic integration",
}
CORRELATION_FEATURES = [
    "log_gdp_o_lag",
    "log_pop_o_lag",
    "log_gdp_d_lag",
    "log_pop_d_lag",
    "log_dist",
    "remoteness_o",
    "remoteness_d",
]


def active_links(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep cross-border observations between existing economies in target years.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Raw observations restricted to existing cross-border country pairs.
    """
    return raw.loc[
        raw.year.between(1996, 2020)
        & raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ]


def coverage_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """Return raw percent missing by year among active cross-border links.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Missingness percentages with variables in rows and trade years in columns.
    """
    cols = [
        "tradeflow_baci",
        "gdp_o",
        "diplo_disagreement",
        "comrelig",
        *BUSINESS_COLUMNS,
    ]
    active = active_links(raw)
    return active[cols].isna().groupby(active.year).mean().mul(100).T


def reciprocal_trade(data: pd.DataFrame) -> pd.DataFrame:
    """Return one pair-year with both trade directions observed per row.

    A is the alphabetically first ISO code. Duplicate direction-year rows, if
    present, are averaged on the log scale before requiring both directions.

    Args:
        data: Input observations in the format described above.

    Returns:
        Pair-year log trade in both directions.
    """
    direction = np.where(data.iso3_o.lt(data.iso3_d), "a_to_b", "b_to_a")
    pairs = data.assign(direction=direction).pivot_table(
        index=["pair_id", "year"],
        columns="direction",
        values="log_trade",
        aggfunc="mean",
    )
    return pairs.reindex(columns=["a_to_b", "b_to_a"]).dropna()


def mirror_trade(raw: pd.DataFrame) -> pd.DataFrame:
    """Return log-positive BACI and contemporary Comtrade declarations.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Observed BACI and Comtrade values transformed to logs.
    """
    trades = active_links(raw)[["tradeflow_baci", *MIRROR_COLUMNS]]
    return np.log(trades.where(trades.gt(0))).dropna(subset=["tradeflow_baci"])


def category_effects(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize observed log-trade contrasts and their sample sizes by group.

    Args:
        data: Input observations in the format described above.

    Returns:
        Sorted binary contrasts and agreement-type summaries.
    """
    binary = []
    for name in (feature for feature in BINARY if feature in data):
        if not data[name].dropna().isin([0, 1]).all():
            continue
        groups = data.groupby(name).log_trade.agg(["size", "mean"])
        if len(groups) == 2:
            binary.append(
                {
                    "feature": name,
                    "contrast": groups.at[1, "mean"] - groups.at[0, "mean"],
                    "n_yes": groups.at[1, "size"],
                    "n_no": groups.at[0, "size"],
                }
            )
    codes = data.rta_type.astype(str).str.removesuffix(".0")
    blank = codes.eq("none")
    codes = codes.mask(blank & data.fta_wto.eq(1), "unrecorded")
    codes = codes.mask(blank & data.fta_wto.isna(), "unknown")
    rta = data.groupby(codes).log_trade.agg(["size", "mean"])
    baseline = rta.at["none", "mean"]
    rta["contrast"] = rta["mean"] - baseline
    codes = rta.index.astype(str).str.removesuffix(".0")
    rta.index = codes.map(lambda code: RTA_LABELS.get(code, code))
    return pd.DataFrame(binary).sort_values("contrast"), rta.sort_values("contrast")


def conditioned_distance(train: pd.DataFrame) -> pd.DataFrame:
    """Summarize the training distance relationship by GDP-product tertile.

    Args:
        train: Training rows with log distance, lagged GDP, and log trade.

    Returns:
        Pooled and within-tertile means on a common training distance grid.
    """
    rows = (
        train[["log_dist", "log_trade", "log_gdp_o_lag", "log_gdp_d_lag"]]
        .dropna()
        .copy()
    )
    rows["bin"] = pd.qcut(rows.log_dist, 25, labels=False, duplicates="drop")
    rows["gdp_group"] = pd.qcut(
        rows.log_gdp_o_lag + rows.log_gdp_d_lag,
        3,
        labels=["Low GDP product", "Middle GDP product", "High GDP product"],
    )
    centers = np.exp(rows.groupby("bin").log_dist.mean())
    grouped = (
        rows.groupby(["bin", "gdp_group"], observed=True)
        .log_trade.agg(["mean", "size"])
        .reset_index()
    )
    overall = (
        rows.groupby("bin")
        .log_trade.agg(["mean", "size"])
        .reset_index()
        .assign(gdp_group="Pooled")
    )
    result = pd.concat([overall, grouped], ignore_index=True)
    result["distance_km"] = result.bin.map(centers)
    return result


def annual_composition(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize row counts, pair counts and trade for each sample year.

    Args:
        data: Cleaned positive-trade observations with undirected pair IDs.

    Returns:
        Annual counts and mean log exports overall and by first sample appearance.
    """
    first_year = data.groupby("pair_id").year.transform("min")
    annual = data.groupby("year").agg(
        observations=("pair_id", "size"),
        pairs=("pair_id", "nunique"),
        mean_log_trade=("log_trade", "mean"),
    )
    new = data.year.eq(first_year)
    annual["first_observed_mean"] = data.loc[new].groupby("year").log_trade.mean()
    annual["previously_observed_mean"] = data.loc[~new].groupby("year").log_trade.mean()
    annual["first_observed_rows"] = data.loc[new].groupby("year").size()
    annual["first_observed_rows"] = annual.first_observed_rows.fillna(0).astype(int)
    return annual


def feature_outliers(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize the observed tails of the numeric gravity features.

    Args:
        data: Cleaned observations with logged lagged size and distance features.

    Returns:
        Nonmissing counts, extrema, and selected quantiles for each feature.
    """
    features = CORRELATION_FEATURES[:5]
    summary = data[features].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    return summary[["count", "min", "1%", "25%", "50%", "75%", "99%", "max"]]
