"""Tests for src.request_log and its API wiring."""
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import prediction, request_log
from src.api import main
from src.api.main import app, get_config
from src.bootstrap import bootstrap
from src.config import Config


@pytest.fixture
def client(cfg: Config) -> Iterator[TestClient]:
    """TestClient with temp config and clean model cache."""
    prediction._cache.clear()
    app.dependency_overrides[get_config] = lambda: cfg
    yield TestClient(app)
    app.dependency_overrides.clear()
    prediction._cache.clear()


def test_empty_log_reads_as_empty_frame(tmp_path: Path) -> None:
    """Reading before any write creates the db and returns empty frames."""
    db = str(tmp_path / "sub" / "r.db")
    assert request_log.read_predictions(db).empty
    assert request_log.read_train_requests(db).empty


def test_prediction_round_trip(tmp_path: Path) -> None:
    """Inputs come back as one column per feature next to prediction and version."""
    db = str(tmp_path / "r.db")
    request_log.log_predictions(db, [{"x": 1.0, "cat": "a"}, {"x": 2.0, "cat": "b"}], [0, 1], 3)
    frame = request_log.read_predictions(db)
    assert list(frame.columns) == ["x", "cat", "ts", "prediction", "model_version"]
    assert frame["prediction"].tolist() == [0, 1] and set(frame["model_version"]) == {3}


def test_train_round_trip(tmp_path: Path) -> None:
    """Train requests keep params, run id and result."""
    db = str(tmp_path / "r.db")
    request_log.log_train(db, {"n_estimators": 3}, "run1", {"promoted": True})
    frame = request_log.read_train_requests(db)
    assert frame["run_id"].tolist() == ["run1"] and '"promoted": true' in frame["result"][0]


def test_api_logs_train_and_predict(client: TestClient, cfg: Config) -> None:
    """Both endpoints write to the db and predict adds an MLflow artifact."""
    run_id = client.post("/train", json={"params": {"n_estimators": 3}}).json()["run_id"]
    assert len(request_log.read_train_requests(cfg.request_db)) == 1
    client.post("/predict", json={"records": [{"x": 0.1, "cat": "a"}, {"x": 0.2, "cat": "b"}]})
    assert len(request_log.read_predictions(cfg.request_db)) == 2
    artifacts = MlflowClient().list_artifacts(run_id, "predict_logs")
    assert len(artifacts) == 1


def test_predict_survives_mlflow_artifact_failure(
    client: TestClient, cfg: Config, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing artifact upload is logged, the prediction still returns 200."""
    bootstrap(cfg)

    def boom(*_: object) -> None:
        raise MlflowException("tracking down")
    monkeypatch.setattr(main, "log_predictions_artifact", boom)
    response = client.post("/predict", json={"records": [{"x": 0.1, "cat": "a"}]})
    assert response.status_code == 200
    assert len(request_log.read_predictions(cfg.request_db)) == 1
