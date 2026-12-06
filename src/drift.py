"""Data drift: training data (reference) vs. logged predict requests (current)."""
import logging
from pathlib import Path
from typing import Any, cast

import pandas as pd
from evidently import Report  # pyright: ignore[reportMissingTypeStubs]
from evidently.core.report import Snapshot  # pyright: ignore[reportMissingTypeStubs]
from evidently.presets import DataDriftPreset  # pyright: ignore[reportMissingTypeStubs]
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Config
from src.registry import get_champion
from src.request_log import read_predictions

LOG_COLUMNS = ["ts", "prediction", "model_version"]
MIN_ROWS = 30  # fewer logged requests make the drift tests meaningless
logger = logging.getLogger(__name__)


class NotEnoughDataError(ValueError):
    """Raised when too few predict requests are logged to compare with the training data."""


def load_reference(cfg: Config) -> pd.DataFrame:
    """Reference data: the training split without the target column."""
    train = pd.read_csv(f"{cfg.data.processed_dir}/train.csv")
    return train.drop(columns=[cfg.data.target])


def load_current(cfg: Config) -> pd.DataFrame:
    """Current data: logged /predict inputs (feature columns only)."""
    return read_predictions(cfg.request_db).drop(columns=LOG_COLUMNS, errors="ignore")


def build_report(reference: pd.DataFrame, current: pd.DataFrame) -> Snapshot:
    """Run the Evidently DataDriftPreset on the columns both frames share."""
    columns = [c for c in reference.columns if c in current.columns]
    return Report([DataDriftPreset()]).run(current.filter(items=columns), reference.filter(items=columns))


def save_html(snapshot: Snapshot, path: str) -> None:
    """Write the report as a standalone HTML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(path)  # pyright: ignore[reportUnknownMemberType]  # evidently ships no types


def drift_summary(snapshot: Snapshot) -> dict[str, Any]:
    """Plain dict: drifted column count/share and the drift score per column."""
    summary: dict[str, Any] = {"drifted_columns": 0, "share": 0.0, "columns": {}}
    data = cast(dict[str, Any], snapshot.dict())  # pyright: ignore[reportUnknownMemberType]
    for metric in data["metrics"]:
        config, value = metric["config"], metric["value"]
        if config["type"].endswith("DriftedColumnsCount"):
            summary["drifted_columns"], summary["share"] = int(value["count"]), float(value["share"])
        elif config["type"].endswith("ValueDrift"):
            summary["columns"][config["column"]] = {"score": float(value), "method": config["method"]}
    return summary


def generate_report(cfg: Config) -> dict[str, Any]:
    """Compare logged requests with the training data, write the HTML report and return the summary."""
    current = load_current(cfg)
    if len(current) < MIN_ROWS:
        raise NotEnoughDataError(f"need at least {MIN_ROWS} logged predictions, found {len(current)}")
    snapshot = build_report(load_reference(cfg), current)
    save_html(snapshot, cfg.drift_report)
    log_report_artifact(cfg)
    return drift_summary(snapshot)


def log_report_artifact(cfg: Config) -> None:
    """Attach the HTML report to the champion's MLflow run (drift/ folder); never fails the caller."""
    champion = get_champion(cfg)
    if champion is None or champion.run_id is None:
        return
    try:
        client = MlflowClient(cfg.mlflow.tracking_uri)
        client.log_artifact(champion.run_id, cfg.drift_report, "drift")  # pyright: ignore[reportUnknownMemberType]
    except MlflowException:
        logger.warning("could not log drift report to MLflow", exc_info=True)
