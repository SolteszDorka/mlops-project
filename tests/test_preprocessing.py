"""Tests for src.preprocessing."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp
from src.config import Config, DataConfig, MlflowConfig, ModelConfig


@pytest.fixture
def df() -> pd.DataFrame:
    """Small booking-like dataset with an ID, free text, a mostly-missing column and gaps."""
    n = 40
    return pd.DataFrame({
        "booking_id": range(n),
        "adr": [80.0 + i % 7 if i % 5 else np.nan for i in range(n)],
        "hotel": ["City Hotel", "Resort Hotel"] * (n // 2),
        "guest_note": [f"note {i}" for i in range(n)],
        "agent": [None] * 30 + ["A1"] * 10,
        "y": [0, 1] * (n // 2),
    })


def _cfg(tmp_path: Path, raw: Path) -> Config:
    return Config(
        data=DataConfig(str(raw), str(tmp_path / "out"), "y", 0.25, 42),
        model=ModelConfig("m", "random_forest", "f1", True, {}),
        mlflow=MlflowConfig("e", "sqlite:///x.db"),
        request_db="r.db",
        drift_report="d.html",
    )


def test_load_data(tmp_path: Path, df: pd.DataFrame) -> None:
    """CSV round-trips."""
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    assert pp.load_data(str(p)).shape == df.shape


def test_clean_drops_unusable_columns(df: pd.DataFrame) -> None:
    """ID, free text and mostly-missing columns are dropped, target is kept."""
    out = pp.clean_data(df, "y")
    assert list(out.columns) == ["adr", "hotel", "y"]


def test_clean_drops_missing_target_and_duplicates(df: pd.DataFrame) -> None:
    """Rows without target and exact duplicates disappear."""
    dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dirty.loc[1, "y"] = np.nan
    assert len(pp.clean_data(dirty, "y")) == len(df) - 1


def test_preprocessor_output_is_numeric_and_complete(df: pd.DataFrame) -> None:
    """Imputation + encoding + scaling leave no NaN and one-hot the category."""
    clean = pp.clean_data(df, "y")
    out = pp.build_preprocessor(clean, "y").fit_transform(clean.drop(columns=["y"]))
    arr = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
    assert not np.isnan(arr).any()
    assert arr.shape == (len(clean), 3)  # adr + two hotel categories
    assert abs(arr[:, 0].mean()) < 1e-9


def test_preprocessor_ignores_unknown_category(df: pd.DataFrame) -> None:
    """An unseen category at predict time must not crash."""
    clean = pp.clean_data(df, "y")
    prep = pp.build_preprocessor(clean, "y").fit(clean.drop(columns=["y"]))
    new = pd.DataFrame({"adr": [30.0], "hotel": ["Unknown Hotel"]})
    assert prep.transform(new).shape[0] == 1


def test_split_is_deterministic_and_stratified(df: pd.DataFrame) -> None:
    """Same seed, same split; class ratio is kept."""
    a, b = pp.split_data(df, "y", 0.25, 42), pp.split_data(df, "y", 0.25, 42)
    pd.testing.assert_frame_equal(a[1], b[1])
    assert len(a[1]) == 10 and a[1]["y"].mean() == 0.5


def test_run_writes_processed_files(tmp_path: Path, df: pd.DataFrame) -> None:
    """End-to-end preprocessing writes train.csv and test.csv."""
    raw = tmp_path / "raw.csv"
    df.to_csv(raw, index=False)
    cfg = _cfg(tmp_path, raw)
    pp.run(cfg)
    assert (tmp_path / "out" / "train.csv").exists()
    assert len(pd.read_csv(tmp_path / "out" / "test.csv")) == 10


def test_run_uses_default_config(tmp_path: Path, df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """run() without arguments loads config.yaml."""
    cfg = _cfg(tmp_path, tmp_path / "raw.csv")
    df.to_csv(cfg.data.raw_path, index=False)
    monkeypatch.setattr(pp, "load_config", lambda: cfg)
    pp.run()
    assert (tmp_path / "out" / "train.csv").exists()


def test_clean_raises_when_no_target_values(df: pd.DataFrame) -> None:
    """All-NaN target is a hard error, not an empty frame."""
    df["y"] = np.nan
    with pytest.raises(ValueError, match="no rows"):
        pp.clean_data(df, "y")


def test_split_without_stratify_for_continuous_target(df: pd.DataFrame) -> None:
    """A many-valued (regression) target is split without stratification."""
    df["y"] = np.arange(len(df), dtype=float)
    train, test = pp.split_data(df, "y", 0.25, 1)
    assert len(train) + len(test) == len(df)


def test_save_processed_creates_directory(tmp_path: Path, df: pd.DataFrame) -> None:
    """Missing output directory is created."""
    pp.save_processed(df, df, str(tmp_path / "a" / "b"))
    assert (tmp_path / "a" / "b" / "test.csv").exists()


def test_replace_keeps_config_frozen(tmp_path: Path) -> None:
    """Config is immutable; dataclasses.replace builds a modified copy."""
    cfg = _cfg(tmp_path, tmp_path / "x.csv")
    assert replace(cfg, request_db="z").request_db == "z"
    with pytest.raises(AttributeError):
        setattr(cfg, "request_db", "z")


def test_all_unique_float_column_is_kept(df: pd.DataFrame) -> None:
    """A continuous measurement with no repeated value is not mistaken for an ID."""
    df["weight"] = [50.0 + i * 0.37 for i in range(len(df))]
    assert "weight" in pp.clean_data(df, "y").columns
    assert "booking_id" not in pp.clean_data(df, "y").columns


def test_date_column_detection() -> None:
    """ISO date strings are dates; numbers, free text and empty columns are not."""
    assert pp.is_date_column(pd.Series(["2016-12-02", "2015-07-16", None]))
    assert not pp.is_date_column(pd.Series(["Resort Hotel", "City Hotel"]))
    assert not pp.is_date_column(pd.Series([1, 2, 3]))
    assert not pp.is_date_column(pd.Series([None, None], dtype=object))


def test_date_parts_and_bad_values() -> None:
    """Year/month/weekday are derived; an unparseable date becomes NaN."""
    parts = pp.date_parts(pd.DataFrame({"d": ["2016-12-02", "nonsense"]}))
    assert list(parts.columns) == ["d_year", "d_month", "d_dayofweek"]
    assert parts.iloc[0].tolist() == [2016, 12, 4]
    assert parts.iloc[1].isna().all()


def test_preprocessor_expands_dates_and_keeps_them_in_clean(df: pd.DataFrame) -> None:
    """A many-valued date column survives cleaning and becomes three numeric features."""
    df["arrival"] = [f"2016-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(len(df))]
    clean = pp.clean_data(df, "y")
    assert "arrival" in clean.columns
    prep = pp.build_preprocessor(clean, "y").fit(clean.drop(columns=["y"]))
    new = pd.DataFrame({"adr": [30.0], "hotel": ["City Hotel"], "arrival": ["not a date"]})
    out = prep.transform(new)
    arr = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
    assert arr.shape == (1, 6) and not np.isnan(arr).any()
