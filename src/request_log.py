"""Request logging into SQLite (a shared Docker volume in compose)."""
import sqlite3
from pathlib import Path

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
