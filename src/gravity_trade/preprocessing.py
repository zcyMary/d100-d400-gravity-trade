"""Build the intensive-margin sample and an auditable feature allowlist."""

import numpy as np
import pandas as pd

from gravity_trade.data import GEOGRAPHY, MACRO, POLICY, SIDES, load_data
from gravity_trade.feature_metadata import FEATURE_METADATA
from gravity_trade.paths import PREPARED, RESULTS

CORE = ["log_gdp_o_lag", "log_gdp_d_lag", "log_dist"]
LINKS = [*GEOGRAPHY, "time_gap", "legal_new_o", "legal_new_d"]
POLICIES = POLICY
MULTILATERAL = ["remoteness_o", "remoteness_d"]
CONTEXT = ["year", "log_pop_o_lag", "log_pop_d_lag"]
FEATURES = CORE + LINKS + POLICIES + MULTILATERAL + CONTEXT
COUNTRY_EFFECTS = ["iso3_o", "iso3_d"]
GLM_FEATURES = CORE + LINKS + POLICIES + CONTEXT + COUNTRY_EFFECTS
CATEGORICAL = [*COUNTRY_EFFECTS, "legal_new_o", "legal_new_d", "rta_type"]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the raw CEPII frame and return modelling rows plus row counts.

    The input includes 1995 for exact calendar lags. The returned audit counts
    rows after each filter. Country IDs remain available for fold-local
    remoteness estimation and Gaussian country fixed effects.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Prepared model rows and sequential sample counts.
    """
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
    data["log_dist"] = np.log(data.dist.where(data.dist.gt(0)))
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
    validate_features(FEATURES)
    observed_features = [name for name in FEATURES if name not in MULTILATERAL]
    columns = [
        "pair_id",
        "tradeflow_baci",
        "log_trade",
        "iso3_o",
        "iso3_d",
        *observed_features,
    ]
    return data[columns], pd.Series(counts)


def validate_features(features: list[str], *, model_name: str | None = None) -> None:
    """Raise when model inputs fall outside the prediction feature allowlist.

    Args:
        features: Names of the predictors to include, in order.
        model_name: Pipeline requesting the features, if known.

    Returns:
        None.
    """
    allowed = GLM_FEATURES if model_name in {"GLM", "GLM-linear"} else FEATURES
    leaked = {
        name
        for name in features
        if name in {"pair_id", "log_trade", "scaled_sci_2021"}
        or name.startswith(("tradeflow", "manuf_", "gdp_source", "country_"))
    }
    forbidden = leaked | (set(features) - set(allowed))
    if forbidden:
        raise ValueError(f"Unexpected or leaking predictors: {sorted(forbidden)}")


def feature_dictionary(data: pd.DataFrame) -> pd.DataFrame:
    """Describe prepared variables and train-fitted inputs in the model manifest.

    Args:
        data: Input observations in the format described above.

    Returns:
        One metadata row per prepared variable or fold-derived feature.
    """
    names = [*data.columns, *(name for name in MULTILATERAL if name not in data)]
    metadata = pd.DataFrame.from_dict(
        {name: FEATURE_METADATA[name] for name in names},
        orient="index",
        columns=["definition", "unit", "source_fields", "construction"],
    )
    metadata["dtype"] = data.dtypes.astype(str).reindex(names, fill_value="float64")
    metadata["missing_share"] = data.isna().mean().reindex(names)
    metadata["stage"] = [
        "training fold" if name in MULTILATERAL else "prepared" for name in names
    ]
    return metadata


def validate_prepared(data: pd.DataFrame) -> None:
    """Validate positivity, years and canonical cross-border keys before saving.

    Args:
        data: Input observations in the format described above.

    Returns:
        None.
    """
    if data.empty or not np.isfinite(data[["log_trade", "tradeflow_baci"]]).all().all():
        raise ValueError("Prepared data must have finite trade targets.")
    if not data.tradeflow_baci.gt(0).all() or not data.year.between(1996, 2020).all():
        raise ValueError("Invalid prepared trade amount or year.")
    if (
        data[["iso3_o", "iso3_d", "pair_id"]].isna().any().any()
        or data.iso3_o.eq(data.iso3_d).any()
    ):
        raise ValueError("Prepared observations must have cross-border identifiers.")
    origins, destinations = data.iso3_o, data.iso3_d
    forward = origins.lt(destinations)
    keys = (
        origins.where(forward, destinations)
        + "|"
        + destinations.where(forward, origins)
    )
    if not data.pair_id.eq(keys).all():
        raise ValueError("Prepared pair_id does not match the two endpoint codes.")


def main() -> None:
    """Write the Parquet, cleaning audit and feature manifest.

    Args:
        None.

    Returns:
        None.
    """
    data, audit = clean(load_data())
    validate_prepared(data)
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_parquet(PREPARED, index=False)
    audit.rename("rows").to_csv(RESULTS / "cleaning.csv")
    feature_dictionary(data).to_csv(RESULTS / "features.csv")
    print(audit.to_string())


if __name__ == "__main__":
    main()
