"""Training: sklearn Pipeline, MLflow run with params, metrics, model and artifacts."""
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import mlflow
import pandas as pd
from mlflow.models import infer_signature  # pyright: ignore[reportUnknownVariableType]
from mlflow.sklearn import log_model  # pyright: ignore[reportUnknownVariableType]
from sklearn.base import BaseEstimator  # pyright: ignore[reportMissingTypeStubs]
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingTypeStubs]
from sklearn.linear_model import LogisticRegression  # pyright: ignore[reportMissingTypeStubs]
from sklearn.metrics import (  # pyright: ignore[reportMissingTypeStubs]
    ConfusionMatrixDisplay,
    accuracy_score,  # pyright: ignore[reportUnknownVariableType]
    f1_score,  # pyright: ignore[reportUnknownVariableType]
    precision_score,  # pyright: ignore[reportUnknownVariableType]
    recall_score,  # pyright: ignore[reportUnknownVariableType]
)
from sklearn.pipeline import Pipeline  # pyright: ignore[reportMissingTypeStubs]

from src.config import Config, load_config
from src.preprocessing import build_preprocessor

matplotlib.use("Agg")  # headless backend, no display in containers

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


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Classification metrics (weighted averages, so multiclass targets work too)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
        "precision": float(precision_score(y_true, y_pred, average="weighted")),
        "recall": float(recall_score(y_true, y_pred, average="weighted")),
    }


@dataclass(frozen=True)
class TrainResult:
    """Outcome of one training run."""

    run_id: str
    model_uri: str
    metrics: dict[str, float]


def load_split(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the processed train and holdout test CSVs."""
    folder = Path(cfg.data.processed_dir)
    return pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")


def train(cfg: Config, params: dict[str, Any] | None = None) -> TrainResult:
    """Fit the pipeline inside one MLflow run; log parameters and holdout metrics."""
    setup_mlflow(cfg)
    train_df, test_df = load_split(cfg)
    target = cfg.data.target
    pipeline = build_pipeline(cfg, train_df, params)
    with mlflow.start_run() as run:
        mlflow.log_params({
            "model_type": cfg.model.type,
            "seed": cfg.data.seed,
            "n_train": len(train_df),
            "n_test": len(test_df),
            **merged_params(cfg, params),
        })
        features = train_df.drop(columns=[target])
        pipeline.fit(features, train_df[target])  # pyright: ignore[reportUnknownMemberType]
        test_x = test_df.drop(columns=[target])
        predictions = cast(Any, pipeline.predict(test_x))  # pyright: ignore[reportUnknownMemberType]
        metrics = compute_metrics(test_df[target], predictions)
        if cfg.model.primary_metric not in metrics:
            raise ValueError(f"primary_metric '{cfg.model.primary_metric}' not in {sorted(metrics)}")
        mlflow.log_metrics(metrics)
        display: Any = ConfusionMatrixDisplay.from_predictions(  # pyright: ignore[reportUnknownMemberType]
            test_df[target], predictions
        )
        figure: Figure = display.figure_
        mlflow.log_figure(figure, "confusion_matrix.png")  # pyright: ignore[reportUnknownMemberType]
        plt.close(figure)
        mlflow.log_dict(asdict(cfg), "config.json")
        info = log_model(
            pipeline,
            name="model",
            signature=infer_signature(test_x, predictions),
            input_example=features.head(5),
            serialization_format="cloudpickle",  # skops refuses tree models; we only load our own artifacts
        )
        return TrainResult(run_id=run.info.run_id, model_uri=info.model_uri, metrics=metrics)


if __name__ == "__main__":
    print(train(load_config()))
