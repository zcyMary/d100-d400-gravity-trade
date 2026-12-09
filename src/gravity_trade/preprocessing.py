"""Build the intensive-margin sample and an auditable feature allowlist."""

from pathlib import Path

import numpy as np
import pandas as pd

from gravity_trade.data import GEOGRAPHY, MACRO, POLICY, SIDES, load_data

CORE = ["log_gdp_o_lag", "log_gdp_d_lag", "log_dist"]
LINKS = [*GEOGRAPHY, "log_distw_harmonic", "time_gap", "legal_new_o", "legal_new_d"]
POLICIES = POLICY
MULTILATERAL = ["iso3_o", "iso3_d"]
CONTEXT = ["year", "log_pop_o_lag", "log_pop_d_lag"]
FEATURES = CORE + LINKS + POLICIES + MULTILATERAL + CONTEXT
CATEGORICAL = ["iso3_o", "iso3_d", "legal_new_o", "legal_new_d", "rta_type"]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Use exact calendar lags and retain observed positive BACI flows."""
    counts = {"years_1995_2020": len(raw)}
    data = raw.loc[
        raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ].copy()
    counts["existing_cross_border"] = len(data)
    macro = pd.concat(
        [
            data[[f"country_id_{side}", "year", *[f"{m}_{side}" for m in MACRO]]]
            .rename(
                columns={
                    f"country_id_{side}": "country_id",
                    **{f"{m}_{side}": m for m in MACRO},
                }
            )
            .drop_duplicates()
            for side in SIDES
        ]
    ).drop_duplicates()
    macro = macro.groupby(["country_id", "year"], as_index=False)[list(MACRO)].median()
    macro["year"] += 1
    data = data.loc[data.year.between(1996, 2020)].copy()
    counts["target_years"] = len(data)
    data = data.loc[data.tradeflow_baci.gt(0)].copy()
    counts["positive_baci"] = len(data)
    for side in SIDES:
        lag = macro.rename(
            columns={
                "country_id": f"country_id_{side}",
                **{m: f"{m}_{side}_lag" for m in MACRO},
            }
        )
        data = data.merge(
            lag, on=[f"country_id_{side}", "year"], how="left", validate="many_to_one"
        )
        for name in ("gdp", "pop"):
            values = data[f"{name}_{side}_lag"]
            data[f"log_{name}_{side}_lag"] = np.log(values.where(values.gt(0)))
    data = data.dropna(subset=CORE[:2]).copy()
    counts["positive_lagged_gdp"] = len(data)
    for name in ("dist", "distw_harmonic"):
        data[f"log_{name}"] = np.log(data[name].where(data[name].gt(0)))
    data["log_trade"] = np.log(data.tradeflow_baci)
    data["time_gap"] = (data.gmt_offset_2020_o - data.gmt_offset_2020_d).abs()
    origin, dest = data.iso3_o.astype(str), data.iso3_d.astype(str)
    data["pair_id"] = (
        origin.where(origin.lt(dest), dest) + "|" + dest.where(origin.lt(dest), origin)
    )
    for category in CATEGORICAL:
        data[category] = (
            data[category]
            .astype("string")
            .fillna("none" if category == "rta_type" else "unknown")
            .astype(str)
        )
    assert not any(
        name.startswith(("tradeflow", "manuf_", "gdp_source", "country_", "scaled_sci"))
        for name in FEATURES
    )
    return data[["pair_id", "tradeflow_baci", "log_trade", *FEATURES]], pd.Series(
        counts
    )


def feature_dictionary(data: pd.DataFrame) -> pd.DataFrame:
    """Describe each model input and record the share missing after cleaning."""
    features = data[FEATURES]
    return pd.DataFrame(
        {
            "dtype": features.dtypes.astype(str),
            "missing_share": features.isna().mean(),
        }
    )


def main() -> None:
    """Write the Parquet, cleaning audit and feature manifest."""
    data, audit = clean(load_data())
    Path("results").mkdir(exist_ok=True)
    data.to_parquet("data/gravity.parquet", index=False)
    audit.rename("rows").to_csv("results/cleaning.csv")
    feature_dictionary(data).to_csv("results/features.csv")
    print(audit.to_string())


if __name__ == "__main__":
    main()
