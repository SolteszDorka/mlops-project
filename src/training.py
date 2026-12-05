"""Training: sklearn Pipeline, MLflow run with params, metrics, model and artifacts."""
from collections.abc import Callable
from typing import Any

import mlflow
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import Config
from src.preprocessing import build_preprocessor

MODELS: dict[str, Callable[..., BaseEstimator]] = {
    "random_forest": RandomForestClassifier,
    "logistic_regression": LogisticRegression,
}


def setup_mlflow(cfg: Config) -> None:
    """Point MLflow at the configured tracking server and select the experiment."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)


def merged_params(cfg: Config, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Config hyperparameters overridden by the optional request parameters."""
    return {**cfg.model.params, **(params or {})}


def build_pipeline(cfg: Config, train_df: pd.DataFrame, params: dict[str, Any] | None = None) -> Pipeline:
    """Preprocessor + model in one sklearn Pipeline, so predict accepts raw columns."""
    factory = MODELS.get(cfg.model.type)
    if factory is None:
        raise ValueError(f"unknown model type '{cfg.model.type}', choose from {sorted(MODELS)}")
    model = factory(random_state=cfg.data.seed, **merged_params(cfg, params))
    return Pipeline([
        ("preprocess", build_preprocessor(train_df, cfg.data.target)),
        ("model", model),
    ])
