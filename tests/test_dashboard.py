"""Dashboard smoke tests with Streamlit's AppTest (no browser, no server)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import request_log
from src.config import Config
from tests.conftest import bookings

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def _run() -> AppTest:
    """Start the app with the temp config (cfg fixture already set CONFIG_PATH)."""
    return AppTest.from_file(APP, default_timeout=120).run()


def test_empty_log_shows_hint_and_warning_on_click(cfg: Config) -> None:
    """No requests: info box, and the button warns instead of crashing."""
    at = _run()
    assert not at.exception
    assert "Még nincs logolt predikció" in at.info[0].value
    at.button[0].click().run()
    assert not at.exception
    assert "Nincs elég logolt adat" in at.warning[0].value


def test_counts_and_report(cfg: Config) -> None:
    """With enough shifted requests the report is generated and embedded."""
    records = bookings(60, 2, shift=400.0)
    request_log.log_predictions(cfg.request_db, records, [i % 2 for i in range(60)], 1)
    request_log.log_train(cfg.request_db, {}, "run", {})
    at = _run()
    assert [m.value for m in at.metric] == ["60", "1"]
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[2].label == "Driftelt oszlopok"
    assert Path(cfg.drift_report).exists()
