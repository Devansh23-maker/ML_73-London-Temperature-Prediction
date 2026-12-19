from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.weather_v3 import UNITS
from thermocast.availability import build_inputs, evaluate, run


@pytest.fixture
def sample():
    n = 400
    dates = pd.date_range("2015-01-01", periods=n)

    history = pd.DataFrame({
        "date": dates,
        "mean_temp": np.arange(n, dtype=float)
    })

    weather = pd.DataFrame({
        name: np.arange(n, dtype=float)
        for name in UNITS
    })

    weather["date"] = dates

    dev = history.iloc[30:].copy().reset_index(drop=True)

    dev["year_sin"] = np.sin(
        2 * np.pi * dev.date.dt.dayofyear / 365.25
    )

    dev["year_cos"] = np.cos(
        2 * np.pi * dev.date.dt.dayofyear / 365.25
    )

    return dev, history, weather


def test_delayed_feature_alignment(sample):
    dev, history, weather = sample

    frame, columns = build_inputs(
        dev, history, weather,
        weather_lag=5,
        temperature_lag=3
    )

    first = frame.iloc[0]

    assert first.latest_temp == 27
    assert first.previous_temp == 26
    assert first.mean_7 == 24
    assert first.pressure_msl_mean_lag_5 == 25
    assert first.pressure_change_lag_5 == 1

    assert np.isfinite(frame[columns]).all().all()


def test_future_observation_isolation(sample):
    dev, history, weather = sample

    before, columns = build_inputs(dev, history, weather, 5, 3)

    changed_history = history.copy()
    changed_weather = weather.copy()

    cutoff = dev.date.iloc[0]

    changed_history.loc[
        changed_history.date >= cutoff, "mean_temp"
    ] += 1000

    changed_weather.loc[
        changed_weather.date >= cutoff, list(UNITS)
    ] += 1000

    after, _ = build_inputs(
        dev, changed_history, changed_weather, 5, 3
    )

    pd.testing.assert_series_equal(
        before.loc[0, columns],
        after.loc[0, columns]
    )


def test_delayed_training_label_boundary(sample, monkeypatch):
    dev, history, weather = sample
    calls = []

    class Model:
        def __init__(self, last_index):
            self.last_index = last_index

        def predict(self, data):
            assert data.index.min() - self.last_index >= 5
            calls.append(True)
            return np.zeros(len(data))

    def fake_fit(train, columns, gap):
        assert gap == 4
        return Model(train.index.max())

    monkeypatch.setattr(
        "thermocast.availability.fit_model",
        fake_fit
    )

    results = evaluate(dev, history, weather, 5, 5)

    assert len(results) == 5
    assert len(calls) == 10


def test_availability_report_consistency():
    root = (
        Path(__file__).resolve().parents[1]
        / "reports" / "v3.1"
    )

    summary = pd.read_csv(root / "availability/summary.csv")
    folds = pd.read_csv(root / "availability/folds.csv")

    assert len(summary) == 11
    assert len(folds) == 55

    counts = folds.groupby(
        ["weather_lag", "temperature_lag"]
    ).days.sum()

    assert (counts == 3650).all()

    cols = ["persistence", "compact", "weather_ridge"]

    expected = folds.groupby(
        ["weather_lag", "temperature_lag"]
    )[cols].mean()

    actual = summary.set_index(
        ["weather_lag", "temperature_lag"]
    )[cols]

    np.testing.assert_allclose(actual, expected)

    original = pd.read_csv(root / "weather/metrics.csv")

    reference = original.loc[
        (original.season == "all") &
        (original.model == "multivariate"),
        "mae"
    ].iloc[0]

    assert actual.loc[(1, 1), "weather_ridge"] == pytest.approx(
        reference, abs=1e-6
    )


def test_prevent_report_overwrite(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()

    marker = output / "protected.txt"
    marker.write_text("preserve")

    with pytest.raises(ValueError, match="already exists"):
        run(tmp_path / "missing.json", output)

    assert marker.read_text() == "preserve"
