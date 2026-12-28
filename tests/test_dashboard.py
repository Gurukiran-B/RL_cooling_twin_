"""Headless smoke tests for the Streamlit dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "visualization" / "dashboard.py")


def test_dashboard_smoke_grid_and_load_changes():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Persistent disclaimer caption must be visible
    captions = [c.value for c in at.caption]
    assert any(
        "Physical parameters are assumed, not measured" in c for c in captions
    )

    # Change grid selector to Coal and Solar, and load level to 1 and 5
    at.sidebar.selectbox[0].select("Coal (1.10 kg CO₂/kWh)").run()
    assert not at.exception

    at.sidebar.slider[0].set_value(5).run()
    assert not at.exception

    at.sidebar.selectbox[0].select("Solar (0.04 kg CO₂/kWh)").run()
    assert not at.exception

    at.sidebar.slider[0].set_value(1).run()
    assert not at.exception
