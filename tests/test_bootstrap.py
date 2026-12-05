"""Tests for src.bootstrap."""
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from src import bootstrap
from src.config import Config
from src.registry import get_champion
from tests.conftest import make_frame


def test_trains_first_champion_once(cfg: Config) -> None:
    """First call trains and promotes; a second call does nothing new."""
    bootstrap.bootstrap(cfg)
    first = get_champion(cfg)
    assert first is not None
    bootstrap.bootstrap(cfg)
    second = get_champion(cfg)
    assert second is not None and second.version == first.version


def test_downloads_raw_and_preprocesses(cfg: Config, tmp_path: Path) -> None:
    """Missing raw data is fetched from raw_url, then split into train/test."""
    source = tmp_path / "source.csv"
    make_frame(100, 3).to_csv(source, index=False)
    fresh = replace(cfg, data=replace(
        cfg.data, raw_path=str(tmp_path / "raw" / "d.csv"), raw_url=source.as_uri(),
        processed_dir=str(tmp_path / "fresh_processed"),
    ))
    bootstrap.bootstrap(fresh)
    assert (tmp_path / "fresh_processed" / "train.csv").exists()
    assert get_champion(fresh) is not None


def test_missing_raw_without_url(cfg: Config, tmp_path: Path) -> None:
    """No file and no URL is an explicit error."""
    broken = replace(cfg, data=replace(cfg.data, raw_path=str(tmp_path / "none.csv"), raw_url=None))
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        bootstrap.ensure_raw_data(broken)


def test_main_entrypoint(cfg: Config) -> None:
    """python -m src.bootstrap uses CONFIG_PATH and finishes."""
    runpy.run_module("src.bootstrap", run_name="__main__")
    assert get_champion(cfg) is not None
