"""Model registry: register runs and promote the champion alias only on improvement."""
import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from src.config import Config

CHAMPION_ALIAS = "champion"


def register_model(cfg: Config, model_uri: str) -> ModelVersion:
    """Register the logged model as a new version (the challenger)."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    return mlflow.register_model(model_uri, cfg.model.name)
