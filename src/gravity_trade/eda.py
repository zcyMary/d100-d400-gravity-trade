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
    """Keep cross-border observations between existing economies in target years."""
    return raw.loc[
        raw.year.between(1996, 2020)
        & raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ]


def coverage_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """Return raw percent missing by year among active cross-border links."""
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
    """Return log-positive BACI and contemporary Comtrade declarations."""
    trades = active_links(raw)[["tradeflow_baci", *MIRROR_COLUMNS]]
    return np.log(trades.where(trades.gt(0))).dropna(subset=["tradeflow_baci"])


def category_effects(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize observed log-trade contrasts and their sample sizes by group."""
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
