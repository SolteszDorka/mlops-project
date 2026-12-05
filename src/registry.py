"""Model registry: register runs and promote the champion alias only on improvement."""
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.entities.model_registry import ModelVersion

from src.config import Config

CHAMPION_ALIAS = "champion"


def register_model(cfg: Config, model_uri: str) -> ModelVersion:
    """Register the logged model as a new version (the challenger)."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    return mlflow.register_model(model_uri, cfg.model.name)


def get_champion(cfg: Config) -> ModelVersion | None:
    """Current champion version, or None while no version carries the alias."""
    client = MlflowClient(cfg.mlflow.tracking_uri, cfg.mlflow.tracking_uri)
    try:
        return client.get_model_version_by_alias(cfg.model.name, CHAMPION_ALIAS)
    except MlflowException as exc:
        if exc.error_code == mlflow.protos.databricks_pb2.ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        raise


def version_metric(cfg: Config, version: ModelVersion) -> float:
    """Primary (holdout) metric that the version's training run logged."""
    run_id = version.run_id
    if run_id is None:
        raise ValueError(f"model version {version.version} has no source run")
    client = MlflowClient(cfg.mlflow.tracking_uri, cfg.mlflow.tracking_uri)
    return client.get_run(run_id).data.metrics[cfg.model.primary_metric]


def is_at_least_as_good(challenger: float, champion: float, greater_is_better: bool) -> bool:
    """True when the challenger metric is equal to or better than the champion's."""
    return challenger >= champion if greater_is_better else challenger <= champion
