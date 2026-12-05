"""Prediction with the champion model."""
from typing import Any

import mlflow
from mlflow.sklearn import load_model

from src.config import Config
from src.registry import CHAMPION_ALIAS, get_champion


class NoChampionError(RuntimeError):
    """Raised when no model version carries the champion alias yet."""


def load_champion(cfg: Config) -> tuple[Any, int]:
    """Load models:/<name>@champion and return it with its version number."""
    champion = get_champion(cfg)
    if champion is None:
        raise NoChampionError("no champion model yet: call POST /train or wait for the bootstrap job")
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    return load_model(f"models:/{cfg.model.name}@{CHAMPION_ALIAS}"), int(champion.version)
