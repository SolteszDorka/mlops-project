"""Data drift: training data (reference) vs. logged predict requests (current)."""
import pandas as pd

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
