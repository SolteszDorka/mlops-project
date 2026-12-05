"""Typed loader for config.yaml with environment overrides."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"


@dataclass(frozen=True)
class DataConfig:
    """Dataset locations and split settings."""

    raw_path: str
    processed_dir: str
    target: str
    test_size: float
    seed: int
    raw_url: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Model type, hyperparameters and promotion metric."""

    name: str
    type: str
    primary_metric: str
    greater_is_better: bool
    params: dict[str, Any]


@dataclass(frozen=True)
class MlflowConfig:
    """MLflow experiment and tracking server settings."""

    experiment: str
    tracking_uri: str


@dataclass(frozen=True)
class Config:
    """Whole application configuration."""

    data: DataConfig
    model: ModelConfig
    mlflow: MlflowConfig
    request_db: str
    drift_report: str


def load_config(path: str | None = None) -> Config:
    """Load config.yaml (path arg, CONFIG_PATH env, or default); MLFLOW_TRACKING_URI and REQUEST_DB override it."""
    cfg_path = Path(path or os.environ.get("CONFIG_PATH", DEFAULT_CONFIG_PATH))
    with open(cfg_path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    mlflow_raw = dict(raw["mlflow"])
    mlflow_raw["tracking_uri"] = os.environ.get("MLFLOW_TRACKING_URI", mlflow_raw["tracking_uri"])
    return Config(
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        mlflow=MlflowConfig(**mlflow_raw),
        request_db=str(os.environ.get("REQUEST_DB", raw["paths"]["request_db"])),
        drift_report=str(raw["paths"].get("drift_report", "reports/drift_report.html")),
    )
