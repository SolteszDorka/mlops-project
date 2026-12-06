"""Orchestration steps against a tiny local HTTP server standing in for the API."""
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError

import pytest

from src import orchestration

ANSWERS: dict[str, tuple[int, dict[str, object]]] = {}


class FakeApi(BaseHTTPRequestHandler):
    """Answers each POST with the status and body stored in ANSWERS for that path."""

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        """Send the canned answer."""
        status, body = ANSWERS[self.path]
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *_: object) -> None:
        """Keep test output quiet."""


@pytest.fixture
def base_url() -> Iterator[str]:
    """Start the fake API on a free port."""
    server = HTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.parametrize("detected", [True, False])
def test_drift_detected_follows_api(base_url: str, detected: bool) -> None:
    """The API's drift_detected flag is passed through."""
    ANSWERS["/drift"] = (200, {"drift_detected": detected, "drifted_columns": int(detected), "share": 0.0})
    assert orchestration.drift_detected(base_url) is detected


def test_not_enough_data_means_no_drift(base_url: str) -> None:
    """A 409 (too few logged requests) skips retraining instead of failing the DAG."""
    ANSWERS["/drift"] = (409, {"detail": "need at least 30 logged predictions"})
    assert orchestration.drift_detected(base_url) is False


def test_other_errors_fail_the_task(base_url: str) -> None:
    """A real API error propagates, so Airflow marks the task failed."""
    ANSWERS["/drift"] = (500, {"detail": "boom"})
    with pytest.raises(HTTPError):
        orchestration.drift_detected(base_url)


def test_retrain_returns_train_response(base_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """retrain() calls /train at API_URL and returns its JSON."""
    ANSWERS["/train"] = (200, {"model_version": 2, "promoted": False})
    monkeypatch.setenv("API_URL", base_url + "/")
    assert orchestration.retrain() == {"model_version": 2, "promoted": False}


def test_missing_api_url_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without API_URL the task fails with a clear message."""
    monkeypatch.delenv("API_URL", raising=False)
    with pytest.raises(RuntimeError, match="API_URL"):
        orchestration.api_url()
