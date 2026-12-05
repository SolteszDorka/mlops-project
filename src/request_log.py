"""Request logging into SQLite (a shared Docker volume in compose)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS train_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    params TEXT NOT NULL,
    run_id TEXT,
    result TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    input TEXT NOT NULL,
    prediction TEXT NOT NULL,
    model_version INTEGER NOT NULL
);
"""


def connect(path: str) -> sqlite3.Connection:
    """Open the log database, creating the folder and tables when missing."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    """UTC timestamp, ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def log_train(path: str, params: dict[str, Any], run_id: str, result: dict[str, Any]) -> None:
    """Store one /train request with its run id and result."""
    with closing(connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO train_requests (ts, params, run_id, result) VALUES (?, ?, ?, ?)",
            (_now(), json.dumps(params), run_id, json.dumps(result)),
        )


def log_predictions(path: str, records: list[dict[str, Any]], predictions: list[Any], model_version: int) -> None:
    """Store every record of a /predict request with its prediction and the model version."""
    ts = _now()
    rows = [(ts, json.dumps(r, default=str), json.dumps(p, default=str), model_version)
            for r, p in zip(records, predictions, strict=True)]
    with closing(connect(path)) as conn, conn:
        conn.executemany("INSERT INTO predictions (ts, input, prediction, model_version) VALUES (?, ?, ?, ?)", rows)
