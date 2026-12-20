"""Integration tests for the Streamlit frontend and FastAPI backend."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.api import app
from frontend import dashboard, client


def configure(monkeypatch, api_url=""):
    monkeypatch.setenv(
        "THERMOCAST_RUN",
        "artifacts/ridge_v2"
    )
    monkeypatch.setenv(
        "THERMOCAST_DATA",
        "data/london_temperature.csv"
    )
    monkeypatch.setenv(
        "THERMOCAST_API_URL",
        api_url
    )


def assert_rendered(at):
    assert not at.exception, str(at.exception)
    assert not at.error, str(at.error)


@pytest.mark.parametrize("mode", ["local", "api"])
def test_dashboard_forecast(monkeypatch, mode):
    posted = []
    base_url = "http://thermocast.test"

    configure(
        monkeypatch,
        base_url if mode == "api" else ""
    )

    with TestClient(app) as backend:

        def api_get(url, **kwargs):
            assert url == base_url + "/health"
            return backend.get("/health")

        def api_post(url, json, **kwargs):
            assert url == base_url + "/predict"
            posted.append(json)
            return backend.post("/predict", json=json)

        if mode == "api":
            monkeypatch.setattr(
                dashboard,
                "requests",
                SimpleNamespace(
                    get=api_get,
                    RequestException=requests.RequestException
                )
            )

            monkeypatch.setattr(
                client,
                "requests",
                SimpleNamespace(post=api_post)
            )

        at = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "app.py",
            default_timeout=45
        ).run()

        assert_rendered(at)

        if mode == "api":
            assert any(
                "API connected" in item.value
                for item in at.sidebar.success
            )

        at.date_input[0].set_value(
            date(2025, 12, 31)
        )

        button = next(
            b for b in at.button
            if b.label == "Run forecast"
        )

        button.click().run()

        assert_rendered(at)

        metrics = {
            m.label: m.value
            for m in at.metric
        }

        assert metrics["Predicted daily mean"].startswith(
            "4.88"
        )

        if mode == "api":
            assert len(posted) == 1
            assert len(posted[0]["history"]) == 365
            assert posted[0]["forecast_date"] == "2025-12-31"
            assert posted[0]["history"][-1]["date"] == "2025-12-30"


@pytest.mark.parametrize(
    "page, heading",
    [
        ("Model Evaluation", "Walk-forward validation"),
        ("Feature Importance", "Permutation feature importance"),
        ("Methodology", "Project methodology"),
        ("V3 research", "V3 research"),
    ]
)
def test_dashboard_navigation(monkeypatch, page, heading):
    configure(monkeypatch)

    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py",
        default_timeout=45
    ).run()

    at.sidebar.radio[0].set_value(page).run()

    assert_rendered(at)

    assert any(
        item.value == heading
        for item in at.subheader
    )


def test_availability_dashboard(monkeypatch):
    configure(monkeypatch)

    at = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py",
        default_timeout=45
    ).run()

    at.sidebar.radio[0].set_value("V3 research").run()

    assert_rendered(at)

    assert any(
        "Observation availability sensitivity" in item.value
        for item in at.markdown
    )

    selector = next(
        item for item in at.radio
        if item.label == "Availability scenario"
    )

    first = at.dataframe[-1].value

    assert len(first) == 6
    assert (first["Temperature lag (days)"] == 1).all()

    selector.set_value("All observations delayed").run()

    assert_rendered(at)

    second = at.dataframe[-1].value

    assert len(second) == 6
    assert (
        second["Weather lag (days)"] ==
        second["Temperature lag (days)"]
    ).all()


def test_v41_serving_label_and_attribution(monkeypatch):
    configure(monkeypatch)
    at = AppTest.from_file(Path("app.py").resolve(), default_timeout=45).run()
    assert_rendered(at)
    assert at.title[0].value == "ThermoCast V4.1"
    assert any("Serving model · V2" in item.value for item in at.caption)
    assert any("Open-Meteo" in item.value and "CC BY 4.0" in item.value for item in at.caption)
