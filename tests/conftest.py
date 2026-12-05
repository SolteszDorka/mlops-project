"""Shared fixtures: a tiny dataset, a temp config and an isolated MLflow store."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config

CONFIG_TEMPLATE = """
data: {{raw_path: raw.csv, processed_dir: "{proc}", target: y, test_size: 0.25, seed: 42}}
model: {{name: test-model, type: random_forest, primary_metric: f1, greater_is_better: true,
        params: {{n_estimators: 5, max_depth: 3}}}}
mlflow: {{experiment: test-exp, tracking_uri: "sqlite:///{db}"}}
paths: {{request_db: "{reqdb}"}}
"""


def make_frame(n: int, seed: int) -> pd.DataFrame:
    """Synthetic classification data with a numeric, a categorical column and gaps."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    frame = pd.DataFrame({
        "x": x,
        "cat": rng.choice(["a", "b", "c"], size=n),
        "y": (x + rng.normal(scale=0.5, size=n) > 0).astype(int),
    })
    frame.loc[::9, "x"] = np.nan
    return frame


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Config pointing at temp files; MLflow writes only below tmp_path."""
    proc = tmp_path / "processed"
    proc.mkdir()
    make_frame(120, 1).to_csv(proc / "train.csv", index=False)
    make_frame(60, 2).to_csv(proc / "test.csv", index=False)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(CONFIG_TEMPLATE.format(
        proc=proc.as_posix(), db=(tmp_path / "mlflow.db").as_posix(), reqdb=(tmp_path / "r.db").as_posix(),
    ), encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # default artifact root ./mlruns lands in tmp
    monkeypatch.setenv("CONFIG_PATH", str(cfg_file))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("REQUEST_DB", raising=False)
    return load_config()
