from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_runs_and_shows_a_forecast():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert any(label.startswith("Forecast for") for label in labels)


def test_app_handles_series_without_forecast():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.toggle[0].set_value(False).run()
    assert not at.exception
