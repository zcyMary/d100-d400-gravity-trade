"""Read the pinned CEPII Gravity release without extracting its full CSV."""

from hashlib import file_digest
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

from gravity_trade.paths import RAW

RELEASE = "Gravity_csv_V202211.zip"
URL = "https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/" + RELEASE
SHA256 = "7ffea0510a536587f2f9295bbafef4a312a36b366acc256eb6d9770fe35e44b1"
SIDES = ("o", "d")
MACRO = ("gdp", "pop", "gdpcap")
GEOGRAPHY = [
    "contig",
    "comlang_off",
    "comlang_ethno",
    "comcol",
    "col45",
    "col_dep_ever",
    "sibling_ever",
    "comrelig",
    "comleg_posttrans",
]
POLICY = [
    "fta_wto",
    "diplo_disagreement",
    "rta_type",
    *[f"{item}_{side}" for side in SIDES for item in ("gatt", "wto", "eu")],
]
MIRROR_COLUMNS = ["tradeflow_comtrade_o", "tradeflow_comtrade_d"]
BUSINESS_COLUMNS = [
    f"entry_{field}_{side}" for field in ("cost", "proc", "time") for side in SIDES
]
EDA_COLUMNS = [*MIRROR_COLUMNS, *BUSINESS_COLUMNS]
COLUMNS = [
    "year",
    "tradeflow_baci",
    "dist",
    *GEOGRAPHY,
    *POLICY,
    *[
        f"{item}_{side}"
        for side in SIDES
        for item in (
            "iso3",
            "country_id",
            "country_exists",
            "gmt_offset_2020",
            "legal_new",
            *MACRO,
        )
    ],
]


def load_data(
    years: tuple[int, int] = (1995, 2020),
    raw_dir: Path = RAW,
    force_download: bool = False,
    *,
    include_eda: bool = False,
) -> pd.DataFrame:
    """Return raw CEPII observations for the inclusive year interval.

    years supplies the first and last calendar years. raw_dir contains the
    versioned ZIP. force_download refreshes it after validating the replacement.
    The frame includes EDA_COLUMNS only when include_eda is true. These are
    diagnostic-only observations. A checksum mismatch raises ValueError.

    Args:
        years: Inclusive first and last extraction years.
        raw_dir: Directory that holds the pinned CEPII archive.
        force_download: Redownload and verify the archive before using it.
        include_eda: Read extra diagnostic-only source columns when true.

    Returns:
        A DataFrame of selected CEPII columns within the inclusive year interval.
    """
    archive = raw_dir / RELEASE
    if force_download or not archive.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        urlretrieve(URL, partial)
        with partial.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Invalid CEPII download: {partial}")
        partial.replace(archive)
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Invalid CEPII checksum. Replace {archive}.")
    with ZipFile(archive) as zipped, zipped.open("Gravity_V202211.csv") as stream:
        chunks = pd.read_csv(
            stream,
            usecols=[*COLUMNS, *EDA_COLUMNS] if include_eda else COLUMNS,
            chunksize=200_000,
        )
        return pd.concat(
            [chunk.loc[chunk.year.between(*years)] for chunk in chunks],
            ignore_index=True,
        )
