from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import DEFAULT_ML_MODEL
import ui.sidebar as sidebar


def test_app_starts_without_external_market_data(monkeypatch):
    monkeypatch.setattr(
        sidebar,
        "render_sidebar",
        lambda: {
            "region": "All",
            "ticker": None,
            "start_date": None,
            "end_date": None,
            "horizon": 1,
            "model": DEFAULT_ML_MODEL,
        },
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=10)

    assert not app.exception, "\n".join(error.message for error in app.exception)
    assert any("Zephyr" in title.value for title in app.title)
    headers = {header.value for header in app.header}
    assert {
        "1. Overview",
        "2. Models & Evaluation",
        "3. AI Forecast",
        "Portfolio",
        "5. Research",
        "6. Scenario Lab",
    } <= headers
