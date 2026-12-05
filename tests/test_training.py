"""Tests for src.training (MLflow writes to a temp store, no server needed)."""
import runpy
from dataclasses import replace

import mlflow
import pytest
from mlflow import MlflowClient

from src import training
from src.config import Config


def test_train_logs_params_metrics_and_artifacts(cfg: Config) -> None:
    """One run holds params, holdout metrics, confusion matrix, config and the model."""
    result = training.train(cfg)
    run = MlflowClient().get_run(result.run_id)
    assert run.data.params["n_estimators"] == "5"
    assert run.data.metrics["f1"] == pytest.approx(result.metrics["f1"])
    files = {a.path for a in MlflowClient().list_artifacts(result.run_id)}
    assert {"confusion_matrix.png", "config.json"} <= files
    assert mlflow.models.get_model_info(result.model_uri).signature is not None


def test_param_override_wins(cfg: Config) -> None:
    """Request hyperparameters override config.yaml."""
    result = training.train(cfg, {"n_estimators": 7})
    assert MlflowClient().get_run(result.run_id).data.params["n_estimators"] == "7"


def test_logistic_regression(cfg: Config) -> None:
    """Model type is chosen from config."""
    lr = replace(cfg, model=replace(cfg.model, type="logistic_regression", params={"C": 0.5}))
    assert training.train(lr).metrics["accuracy"] > 0.5


def test_unknown_model_type(cfg: Config) -> None:
    """Unknown model type fails with a helpful message."""
    bad = replace(cfg, model=replace(cfg.model, type="svm"))
    train_df, _ = training.load_split(cfg)
    with pytest.raises(ValueError, match="unknown model type"):
        training.build_pipeline(bad, train_df)


def test_unknown_primary_metric(cfg: Config) -> None:
    """A primary metric we do not compute is rejected."""
    bad = replace(cfg, model=replace(cfg.model, primary_metric="auc"))
    with pytest.raises(ValueError, match="primary_metric"):
        training.train(bad)


def test_main_entrypoint(cfg: Config, capsys: pytest.CaptureFixture[str]) -> None:
    """python -m src.training trains using CONFIG_PATH."""
    runpy.run_module("src.training", run_name="__main__")
    assert "TrainResult" in capsys.readouterr().out
