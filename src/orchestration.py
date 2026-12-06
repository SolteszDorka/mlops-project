"""Drift-then-retrain steps the Airflow DAG runs; standard library only, so the Airflow image needs nothing extra."""
import json
import os
import urllib.error
import urllib.request
from typing import Any

TIMEOUT_S = 600  # /train runs a full training


def api_url() -> str:
    """Base URL of the MLOps API (API_URL env var)."""
    url = os.environ.get("API_URL")
    if not url:
        raise RuntimeError("API_URL is not set")
    return url.rstrip("/")


def post(path: str, base_url: str | None = None) -> dict[str, Any]:
    """POST an empty body to the API and return the JSON answer."""
    request = urllib.request.Request(f"{base_url or api_url()}{path}", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        body: dict[str, Any] = json.loads(response.read())
        return body


def drift_detected(base_url: str | None = None) -> bool:
    """Run the drift report through the API; too few logged requests count as no drift."""
    try:
        return bool(post("/drift", base_url)["drift_detected"])
    except urllib.error.HTTPError as exc:
        if exc.code == 409:  # not enough logged predictions yet
            return False
        raise


def retrain(base_url: str | None = None) -> dict[str, Any]:
    """Train a challenger through the API; the API promotes it only if it is at least as good."""
    return post("/train", base_url)
