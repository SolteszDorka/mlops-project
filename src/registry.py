"""Model registry: register runs and promote the champion alias only on improvement."""
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.entities.model_registry import ModelVersion

from src.config import Config

CHAMPION_ALIAS = "champion"


@dataclass(frozen=True)
class Promotion:
    """Result of a champion/challenger decision."""

    version: int
    promoted: bool
    challenger_metric: float
    champion_metric: float | None


def register_model(cfg: Config, model_uri: str) -> ModelVersion:
    """Register the logged model as a new version (the challenger)."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    return mlflow.register_model(model_uri, cfg.model.name)  # pyright: ignore[reportUnknownMemberType]


def get_champion(cfg: Config) -> ModelVersion | None:
    """Current champion version, or None while no version carries the alias."""
    client = MlflowClient(cfg.mlflow.tracking_uri, cfg.mlflow.tracking_uri)
    try:
        return client.get_model_version_by_alias(cfg.model.name, CHAMPION_ALIAS)
    except MlflowException as exc:
        missing = {ErrorCode.Name(RESOURCE_DOES_NOT_EXIST), ErrorCode.Name(INVALID_PARAMETER_VALUE)}
        # MLflow: missing alias = INVALID_PARAMETER_VALUE "not found"; missing model = RESOURCE_DOES_NOT_EXIST
        if exc.error_code in missing and "not found" in str(exc).lower():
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


def promote_if_better(cfg: Config, version: ModelVersion) -> Promotion:
    """Move the champion alias to `version` only if it is at least as good; tag the run either way."""
    client = MlflowClient(cfg.mlflow.tracking_uri, cfg.mlflow.tracking_uri)
    champion = get_champion(cfg)
    challenger_metric = version_metric(cfg, version)
    champion_metric = version_metric(cfg, champion) if champion else None
    promoted = champion_metric is None or is_at_least_as_good(
        challenger_metric, champion_metric, cfg.model.greater_is_better,
    )
    if promoted:
        client.set_registered_model_alias(cfg.model.name, CHAMPION_ALIAS, version.version)
    if version.run_id:
        tags = {
            "promotion": "accepted" if promoted else "rejected",
            "promotion_challenger_metric": str(challenger_metric),
            "promotion_champion_metric": str(champion_metric),
        }
        for key, value in tags.items():
            client.set_tag(version.run_id, key, value)
    return Promotion(int(version.version), promoted, challenger_metric, champion_metric)


def register_and_promote(cfg: Config, model_uri: str) -> Promotion:
    """Register the model URI as a new version and run the champion/challenger decision."""
    return promote_if_better(cfg, register_model(cfg, model_uri))
