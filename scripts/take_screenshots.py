"""Take the README screenshots with Playwright; needs a running `docker compose up`.

pip install playwright && playwright install chromium
python -m scripts.take_screenshots
"""
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import Page, sync_playwright

from src.config import load_config

API, MLFLOW, DASHBOARD = "http://localhost:8000", "http://localhost:5000", "http://localhost:8501"
AIRFLOW, DAG_ID = "http://localhost:8080", "drift_retrain"
OUT = Path("docs/screenshots")


def wait_for_health(timeout: int = 180) -> None:
    """Block until GET /health answers 200."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{API}/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(3)
    raise TimeoutError("API /health did not answer in time")


def swagger_shot(page: Page, operation: str, filename: str) -> None:
    """Open one Swagger operation, Try it out, Execute, and save a full-page image with the 200 response."""
    page.goto(f"{API}/docs")
    page.locator(f"#operations-default-{operation} .opblock-summary-control").click()
    page.get_by_role("button", name="Try it out").click()
    page.get_by_role("button", name="Execute").click()
    page.locator(".live-responses-table .response-col_status", has_text="200").wait_for(timeout=120_000)
    page.screenshot(path=str(OUT / filename), full_page=True)


def mlflow_shots(page: Page, experiment: str, model: str) -> None:
    """Experiment runs, one run's details and the model registry."""
    found = httpx.get(f"{MLFLOW}/api/2.0/mlflow/experiments/get-by-name", params={"experiment_name": experiment})
    exp_id = found.json()["experiment"]["experiment_id"]
    page.goto(f"{MLFLOW}/#/experiments/{exp_id}")
    page.get_by_text("Runs").first.wait_for()
    page.wait_for_timeout(3000)
    page.screenshot(path=str(OUT / "mlflow_experiments.png"), full_page=True)
    search = {"experiment_ids": [exp_id], "max_results": 1}
    run_id = httpx.post(f"{MLFLOW}/api/2.0/mlflow/runs/search", json=search).json()["runs"][0]["info"]["run_id"]
    page.goto(f"{MLFLOW}/#/experiments/{exp_id}/runs/{run_id}")
    page.wait_for_timeout(4000)
    page.screenshot(path=str(OUT / "mlflow_run.png"), full_page=True)
    page.goto(f"{MLFLOW}/#/experiments/{exp_id}/runs/{run_id}/artifacts")
    page.wait_for_timeout(4000)
    page.screenshot(path=str(OUT / "mlflow_run_artifacts.png"), full_page=True)
    page.goto(f"{MLFLOW}/#/models/{model}")
    page.wait_for_timeout(4000)
    page.screenshot(path=str(OUT / "mlflow_registry.png"), full_page=True)


def streamlit_shot(page: Page) -> None:
    """Press the report button, wait for the embedded Evidently report, save the full page."""
    page.set_viewport_size({"width": 1400, "height": 2800})  # Streamlit scrolls an inner container: be tall
    page.goto(DASHBOARD)
    page.get_by_role("button", name="Report generálása").click()
    page.locator("iframe").first.wait_for(timeout=180_000)
    page.wait_for_timeout(8000)
    page.screenshot(path=str(OUT / "streamlit_evidently.png"), full_page=True)


def airflow_shot(page: Page) -> None:
    """Trigger the drift_retrain DAG, wait for the run to finish, save the DAG page with its runs."""
    runs = f"{AIRFLOW}/api/v2/dags/{DAG_ID}/dagRuns"
    httpx.patch(f"{AIRFLOW}/api/v2/dags/{DAG_ID}", json={"is_paused": False}).raise_for_status()
    run_id = httpx.post(runs, json={"logical_date": None}).raise_for_status().json()["dag_run_id"]
    for _ in range(60):
        state = httpx.get(f"{runs}/{run_id}").json()["state"]
        if state in ("success", "failed"):
            break
        time.sleep(5)
    page.set_viewport_size({"width": 1400, "height": 900})
    page.goto(f"{AIRFLOW}/dags/{DAG_ID}")
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(3000)
    page.screenshot(path=str(OUT / "airflow_dag.png"), full_page=True)


def main() -> None:
    """Warm the system up (train + traffic), then take all browser screenshots."""
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    wait_for_health()
    httpx.post(f"{API}/train", timeout=300).raise_for_status()
    subprocess.run([sys.executable, "-m", "scripts.simulate_traffic"], check=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        swagger_shot(page, "predict_endpoint_predict_post", "api_predict_swagger.png")
        swagger_shot(page, "train_endpoint_train_post", "api_train_swagger.png")
        mlflow_shots(page, cfg.mlflow.experiment, cfg.model.name)
        streamlit_shot(page)
        airflow_shot(page)
        browser.close()


if __name__ == "__main__":
    main()
