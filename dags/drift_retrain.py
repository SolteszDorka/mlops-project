"""Daily: drift report, then /train if drift is found. Thin layer over src.orchestration."""
from datetime import datetime
from typing import Any

from airflow.sdk import dag, task

from src.orchestration import drift_detected, retrain


@dag(schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False, tags=["mlops"])
def drift_retrain() -> None:
    """Check drift through the API and retrain only when drift is found."""

    @task.short_circuit
    def check_drift() -> bool:
        """Generate the drift report; False skips the training task."""
        return drift_detected()

    @task
    def train() -> dict[str, Any]:
        """Call /train; the API decides about promotion."""
        return retrain()

    check_drift() >> train()


drift_retrain()
