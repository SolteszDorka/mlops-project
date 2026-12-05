"""Training: sklearn Pipeline, MLflow run with params, metrics, model and artifacts."""
import mlflow

from src.config import Config


def setup_mlflow(cfg: Config) -> None:
    """Point MLflow at the configured tracking server and select the experiment."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
