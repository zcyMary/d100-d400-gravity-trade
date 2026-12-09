"""Validate archive checks independently of the CEPII server."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from gravity_trade import data


def test_reject_bad_checksum(tmp_path: Path) -> None:
    """Refuse to parse content that fails source integrity validation."""
    (tmp_path / data.RELEASE).write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="checksum"):
        data.load_data(raw_dir=tmp_path)


def test_load_verified_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read requested years and only the expected schema from a verified ZIP."""
    records = pd.DataFrame({column: [1, 2] for column in data.COLUMNS})
    records["year"] = [1995, 2020]
    records["unused"] = [0, 0]
    archive = tmp_path / data.RELEASE
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", records.to_csv(index=False))
    monkeypatch.setattr(data, "SHA256", sha256(archive.read_bytes()).hexdigest())
    actual = data.load_data(years=(2020, 2020), raw_dir=tmp_path)
    assert actual.year.to_list() == [2020]
    assert set(actual) == set(data.COLUMNS)


def test_eda_columns_are_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep contemporary mirror flows and start-up measures out of default loads."""
    columns = [*data.COLUMNS, *data.EDA_COLUMNS]
    records = pd.DataFrame({column: [2020] for column in columns})
    archive = tmp_path / data.RELEASE
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", records.to_csv(index=False))
    monkeypatch.setattr(data, "SHA256", sha256(archive.read_bytes()).hexdigest())
    assert set(data.load_data(raw_dir=tmp_path, include_eda=True)) == set(columns)
    assert not set(data.load_data(raw_dir=tmp_path)) & set(data.EDA_COLUMNS)
