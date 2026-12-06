"""API tests with TestClient (no running server; MLflow in a temp store)."""
from collections.abc import Iterator
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src.api.main import app, get_config
from src import request_log
from src.config import Config
from tests.conftest import bookings


@pytest.fixture
def client(cfg: Config) -> Iterator[TestClient]:
    """TestClient whose config dependency points at the temp setup."""
    app.dependency_overrides[get_config] = lambda: cfg
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_without_champion(client: TestClient) -> None:
    """Fresh registry: healthy, but no champion yet."""
    body = client.get("/health").json()
    assert body == {"status": "ok", "champion_version": None}


def test_train_promotes_first_model(client: TestClient) -> None:
    """First /train gives version 1, promoted; /health then reports it."""
    response = client.post("/train", json={"params": {"n_estimators": 3}})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == 1 and body["promoted"] is True
    assert set(body["metrics"]) >= {"f1", "accuracy"}
    assert client.get("/health").json()["champion_version"] == 1


def test_train_body_is_optional(client: TestClient) -> None:
    """POST /train without a body uses config defaults."""
    assert client.post("/train").status_code == 200


def test_train_logs_request_and_response_artifacts(client: TestClient) -> None:
    """The request and response end up on the MLflow run."""
    run_id = client.post("/train", json={"params": {"max_depth": 2}}).json()["run_id"]
    files = {a.path for a in MlflowClient().list_artifacts(run_id)}
    assert {"train_request.json", "train_response.json"} <= files


def test_train_rejects_unknown_hyperparameter(client: TestClient) -> None:
    """A hyperparameter the model does not have is a 422, not a 500."""
    response = client.post("/train", json={"params": {"nope": 1}})
    assert response.status_code == 422
    assert "invalid training parameters" in response.json()["detail"]


def test_train_without_processed_data(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Missing processed CSVs give a 409 with a hint."""
    empty = tmp_path_factory.mktemp("empty")
    broken = replace(cfg, data=replace(cfg.data, processed_dir=str(empty)))
    app.dependency_overrides[get_config] = lambda: broken
    try:
        response = TestClient(app).post("/train")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 409
    assert "run preprocessing" in response.json()["detail"]


def test_get_config_is_cached(cfg: Config) -> None:
    """The real dependency loads config once (CONFIG_PATH comes from the fixture)."""
    get_config.cache_clear()
    assert get_config() is get_config()
    get_config.cache_clear()


def test_drift_needs_logged_predictions(client: TestClient) -> None:
    """Without logged requests /drift is a 409, not a 500."""
    response = client.post("/drift")
    assert response.status_code == 409
    assert "at least" in response.json()["detail"]


def test_drift_reports_shifted_traffic(client: TestClient, cfg: Config) -> None:
    """Shifted logged requests give drift_detected true."""
    request_log.log_predictions(cfg.request_db, bookings(60, 9, 400.0), [0] * 60, 1)
    body = client.post("/drift").json()
    assert body["drift_detected"] is True and body["drifted_columns"] >= 1
