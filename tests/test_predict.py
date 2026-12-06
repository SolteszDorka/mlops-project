"""Tests for POST /predict and src.prediction."""
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src import prediction
from src.api.main import app, get_config
from src.bootstrap import bootstrap
from src.config import Config
from src.registry import register_and_promote
from src.training import train
from tests.conftest import RECORD, bookings


@pytest.fixture
def client(cfg: Config) -> Iterator[TestClient]:
    """TestClient with the temp config and a clean model cache."""
    prediction._cache.clear()
    app.dependency_overrides[get_config] = lambda: cfg
    yield TestClient(app)
    app.dependency_overrides.clear()
    prediction._cache.clear()


def test_predict_without_champion_is_503(client: TestClient) -> None:
    """Before any training the API explains what is missing."""
    response = client.post("/predict", json={"records": [RECORD]})
    assert response.status_code == 503
    assert "no champion" in response.json()["detail"]


def test_predict_single_and_batch(client: TestClient, cfg: Config) -> None:
    """One record and a batch both work; version matches the champion."""
    bootstrap(cfg)
    one = client.post("/predict", json={"records": [RECORD]}).json()
    assert len(one["predictions"]) == 1 and one["model_version"] == 1
    batch = client.post("/predict", json={"records": [RECORD, *bookings(2, 7)]})
    assert batch.status_code == 200 and len(batch.json()["predictions"]) == 3


def test_model_is_cached_per_version(client: TestClient, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """The champion is loaded once, not on every request."""
    bootstrap(cfg)
    calls: list[str] = []
    real = prediction.load_model
    monkeypatch.setattr(prediction, "load_model", lambda uri: calls.append(uri) or real(uri))
    for _ in range(3):
        client.post("/predict", json={"records": [RECORD]})
    assert calls == ["models:/test-model/1"]


def test_schema_rejects_bad_records(client: TestClient, cfg: Config) -> None:
    """The Pydantic schema built from the dataset columns rejects missing, unknown and invalid fields."""
    bootstrap(cfg)
    missing = {k: v for k, v in RECORD.items() if k != "lead_time"}
    for bad in (missing, {**RECORD, "extra": 1}, {**RECORD, "arrival_date": "2017-02-30"}, {**RECORD, "adults": -1}):
        response = client.post("/predict", json={"records": [bad]})
        assert response.status_code == 422, bad


def test_pipeline_value_error_is_422(client: TestClient, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ValueError from the model is still answered with 422, not 500."""
    bootstrap(cfg)

    def boom(*_: object) -> None:
        raise ValueError("bad value")
    monkeypatch.setattr("src.api.main.predict", boom)
    response = client.post("/predict", json={"records": [RECORD]})
    assert response.status_code == 422 and "invalid records" in response.json()["detail"]


def test_empty_and_oversized_batches_are_rejected(client: TestClient) -> None:
    """Pydantic limits the batch to 1..1000 records."""
    assert client.post("/predict", json={"records": []}).status_code == 422
    assert client.post("/predict", json={"records": [RECORD] * 1001}).status_code == 422


def test_new_champion_is_picked_up(client: TestClient, cfg: Config) -> None:
    """After a promotion the next request uses (and reports) the new version."""
    bootstrap(cfg)
    assert client.post("/predict", json={"records": [RECORD]}).json()["model_version"] == 1
    result = train(cfg)
    MlflowClient().log_metric(result.run_id, "f1", 1.0)
    assert register_and_promote(cfg, result.model_uri).promoted
    assert client.post("/predict", json={"records": [RECORD]}).json()["model_version"] == 2
