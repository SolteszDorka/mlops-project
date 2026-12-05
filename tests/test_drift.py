"""Tests for src.drift."""
from dataclasses import replace
from pathlib import Path

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import drift, request_log
from src.bootstrap import bootstrap
from src.config import Config


def _log(cfg: Config, shift: float, n: int = 60) -> None:
    """Log n synthetic predict requests, x shifted by `shift`."""
    records = [{"x": (i % 10) / 5 - 1 + shift, "cat": "abc"[i % 3]} for i in range(n)]
    request_log.log_predictions(cfg.request_db, records, [0] * n, 1)


def test_reference_has_no_target(cfg: Config) -> None:
    """Reference = train features only."""
    assert list(drift.load_reference(cfg).columns) == ["x", "cat"]


def test_current_drops_log_columns(cfg: Config) -> None:
    """Current = logged inputs without ts/prediction/model_version."""
    _log(cfg, 0.0, 5)
    assert list(drift.load_current(cfg).columns) == ["x", "cat"]


def test_too_few_rows_raises(cfg: Config) -> None:
    """An empty or tiny log is a clear NotEnoughDataError, not a crash."""
    with pytest.raises(drift.NotEnoughDataError, match="at least"):
        drift.generate_report(cfg)
    _log(cfg, 0.0, 5)
    with pytest.raises(drift.NotEnoughDataError, match="found 5"):
        drift.generate_report(cfg)


def test_shifted_data_is_detected(cfg: Config, tmp_path: Path) -> None:
    """A big shift in x is reported as drift and the HTML is written."""
    cfg = replace(cfg, drift_report=str(tmp_path / "out" / "report.html"))
    _log(cfg, 8.0)
    summary = drift.generate_report(cfg)
    assert Path(cfg.drift_report).read_text(encoding="utf-8").lstrip().startswith("<")
    assert summary["drifted_columns"] >= 1
    assert set(summary["columns"]) == {"x", "cat"}
    assert summary["columns"]["x"]["method"]


def test_report_artifact_is_attached_to_champion_run(cfg: Config, tmp_path: Path) -> None:
    """With a champion, the report appears under drift/ on its run."""
    cfg = replace(cfg, drift_report=str(tmp_path / "report.html"))
    bootstrap(cfg)
    _log(cfg, 8.0)
    drift.generate_report(cfg)
    champion = drift.get_champion(cfg)
    assert champion is not None and champion.run_id is not None
    assert [a.path for a in MlflowClient().list_artifacts(champion.run_id, "drift")] == ["drift/report.html"]


def test_artifact_failure_is_swallowed(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MLflow errors do not break report generation."""
    cfg = replace(cfg, drift_report=str(tmp_path / "report.html"))
    bootstrap(cfg)
    _log(cfg, 8.0)

    def boom(*_: object) -> None:
        raise MlflowException("down")
    monkeypatch.setattr(MlflowClient, "log_artifact", boom)
    assert drift.generate_report(cfg)["columns"]


def test_log_artifact_without_champion_is_noop(cfg: Config) -> None:
    """No champion, nothing to attach to."""
    drift.log_report_artifact(cfg)
