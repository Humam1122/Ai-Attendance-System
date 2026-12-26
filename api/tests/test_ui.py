from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_login_screen_renders_without_exceptions():
    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    app = AppTest.from_file(app_path)
    app.run(timeout=30)
    assert len(app.exception) == 0
