"""Data drift: training data (reference) vs. logged predict requests (current)."""
from pathlib import Path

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
