"""Prediction with the champion model."""
from typing import Any

import mlflow
import pandas as pd
from mlflow.sklearn import load_model  # pyright: ignore[reportUnknownVariableType]

from src.config import Config
from src.registry import get_champion


class NoChampionError(RuntimeError):
    """Raised when no model version carries the champion alias yet."""


_cache: dict[tuple[str, int], Any] = {}


def load_champion(cfg: Config) -> tuple[Any, int]:
    """Resolve the champion alias and load that exact version (cached per version), with its number."""
    champion = get_champion(cfg)
    if champion is None:
        raise NoChampionError("no champion model yet: call POST /train or wait for the bootstrap job")
    version = int(champion.version)
    key = (cfg.mlflow.tracking_uri + cfg.model.name, version)
    if key not in _cache:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        # load the version the alias pointed to, not the alias again: /train may move it in between
        _cache[key] = load_model(f"models:/{cfg.model.name}/{version}")
    return _cache[key], version


def predict(cfg: Config, records: list[dict[str, Any]]) -> tuple[list[Any], int]:
    """Predict for raw records with the champion pipeline; returns predictions and model version."""
    model, version = load_champion(cfg)
    predictions = model.predict(pd.DataFrame(records))
    return predictions.tolist(), version
