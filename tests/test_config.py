"""Tests for src.config."""
from pathlib import Path

import pytest

from src.config import load_config

YAML = """
data: {raw_path: a.csv, processed_dir: out, target: y, test_size: 0.3, seed: 1}
model: {name: m, type: random_forest, primary_metric: f1, greater_is_better: true, params: {n_estimators: 5}}
mlflow: {experiment: e, tracking_uri: "sqlite:///x.db"}
paths: {request_db: r.db}
"""


@pytest.fixture
def cfg_file(tmp_path: Path) -> str:
    """Write a minimal config file and return its path."""
    p = tmp_path / "config.yaml"
    p.write_text(YAML, encoding="utf-8")
    return str(p)


def test_load_values(cfg_file: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Values from the yaml end up in typed dataclasses."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("REQUEST_DB", raising=False)
    cfg = load_config(cfg_file)
    assert cfg.data.target == "y"
    assert cfg.data.raw_url is None
    assert cfg.model.params == {"n_estimators": 5}
    assert cfg.mlflow.tracking_uri == "sqlite:///x.db"
    assert cfg.request_db == "r.db"


def test_env_overrides(cfg_file: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables win over yaml."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("REQUEST_DB", "/app/logs/requests.db")
    cfg = load_config(cfg_file)
    assert cfg.mlflow.tracking_uri == "http://mlflow:5000"
    assert cfg.request_db == "/app/logs/requests.db"


def test_config_path_env(cfg_file: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """CONFIG_PATH env selects the file when no argument is given."""
    monkeypatch.setenv("CONFIG_PATH", cfg_file)
    assert load_config().data.raw_path == "a.csv"
