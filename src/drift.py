"""Data drift: training data (reference) vs. logged predict requests (current)."""
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from src.config import Config
from src.request_log import read_predictions

LOG_COLUMNS = ["ts", "prediction", "model_version"]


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
    return Report([DataDriftPreset()]).run(current[columns], reference[columns])


def save_html(snapshot: Snapshot, path: str) -> None:
    """Write the report as a standalone HTML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(path)


def drift_summary(snapshot: Snapshot) -> dict[str, Any]:
    """Plain dict: drifted column count/share and the drift score per column."""
    summary: dict[str, Any] = {"drifted_columns": 0, "share": 0.0, "columns": {}}
    for metric in snapshot.dict()["metrics"]:
        config, value = metric["config"], metric["value"]
        if config["type"].endswith("DriftedColumnsCount"):
            summary["drifted_columns"], summary["share"] = int(value["count"]), float(value["share"])
        elif config["type"].endswith("ValueDrift"):
            summary["columns"][config["column"]] = {"score": float(value), "method": config["method"]}
    return summary
