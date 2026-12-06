"""Shared fixtures: a small synthetic hotel booking dataset, a temp config and an isolated MLflow store."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config

CONFIG_TEMPLATE = """
data: {{raw_path: raw.csv, processed_dir: "{proc}", target: is_canceled, test_size: 0.25, seed: 42}}
model: {{name: test-model, type: random_forest, primary_metric: f1, greater_is_better: true,
        params: {{n_estimators: 5, max_depth: 3}}}}
mlflow: {{experiment: test-exp, tracking_uri: "sqlite:///{db}"}}
paths: {{request_db: "{reqdb}"}}
"""


FEATURES = [
    "arrival_date", "hotel", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "market_segment", "deposit_type", "adr",
]
RECORD = {
    "arrival_date": "2016-12-02", "hotel": "Resort Hotel", "lead_time": 203, "stays_in_weekend_nights": 2,
    "stays_in_week_nights": 5, "adults": 2, "market_segment": "Direct", "deposit_type": "No Deposit", "adr": 66.8,
}


def make_frame(n: int, seed: int) -> pd.DataFrame:
    """Synthetic bookings with the real dataset's columns; long lead times and Non Refund cancel more."""
    rng = np.random.default_rng(seed)
    lead_time = rng.integers(0, 300, size=n)
    deposit = rng.choice(["No Deposit", "Non Refund"], size=n, p=[0.8, 0.2])
    arrival = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 700, size=n), unit="D")
    frame = pd.DataFrame({
        "arrival_date": arrival.strftime("%Y-%m-%d"),
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], size=n),
        "lead_time": lead_time,
        "stays_in_weekend_nights": rng.integers(0, 3, size=n),
        "stays_in_week_nights": rng.integers(0, 6, size=n),
        "adults": rng.integers(1, 4, size=n),
        "market_segment": rng.choice(["Online TA", "Groups", "Direct"], size=n),
        "deposit_type": deposit,
        "adr": rng.normal(100, 30, size=n).round(2),
    })
    score = lead_time / 300 + (deposit == "Non Refund") + rng.normal(0, 0.3, size=n)
    frame["is_canceled"] = (score > 0.8).astype(int)
    return frame


def bookings(n: int, seed: int, shift: float = 0.0) -> list[dict[str, object]]:
    """n booking records for /predict or the request log; lead_time and adr moved by `shift` days/currency."""
    frame = make_frame(n, seed).drop(columns=["is_canceled"])
    frame["lead_time"] = frame["lead_time"] + int(shift)
    frame["adr"] = frame["adr"] + shift
    return frame.to_dict(orient="records")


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
