from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from backend.api import health
from scripts.prospective import issue
from scripts.weather_v3 import UNITS, lagged_candidates, validate
from thermocast.horizons import direct, evaluate, partition, radius, summarize
from thermocast.inference import analyze, block_test, climatology
from thermocast.research import (GRID, GROUPS, REPORT, development, estimator,
                                 nested, search)


@pytest.fixture(scope="module")
def dev():
    return development()[0]


def test_api_default(monkeypatch):
    monkeypatch.delenv("THERMOCAST_RUN", raising=False)
    assert health() == dict(status="ready", model="Ridge alpha=100.0", live_weather=False)


def test_grid_and_fold_local_scaling(dev):
    assert set(GROUPS["cyclic_lags"]) == set(GROUPS["full"][5:])
    assert {10.**i for i in range(-3, 4)} <= {a for _, scaled, a in GRID if scaled}
    x = dev[GROUPS["compact"]]
    fitted = estimator(True, 10).fit(x.iloc[:500], dev.mean_temp.iloc[:500])
    fitted.predict(x.iloc[500:])
    np.testing.assert_allclose(fitted[0].mean_, x.iloc[:500].mean())
    with pytest.raises(ValueError):
        search(dev.iloc[::-1], 3)


def test_reference_and_nested_replay(dev):
    rows = nested(dev)
    old = pd.read_csv("artifacts/advanced_gb_v2/validation_predictions.csv")
    ridge = old[old.Model == "Ridge alpha=100.0"]
    assert rows.date.dt.strftime("%Y-%m-%d").tolist() == ridge.Date.tolist()
    np.testing.assert_allclose(rows.reference, ridge.Predicted, atol=1e-9)
    saved = pd.read_csv(REPORT / "nested.csv", parse_dates=["date"])
    pd.testing.assert_frame_equal(rows, saved, atol=1e-8)
    summary, tests = analyze(dev, rows)
    assert summary.query("model == 'selected' and season != 'all'").days.sum() == len(rows)
    assert len(tests) == 9


def test_climatology_training_only(dev):
    dates = pd.Series(pd.to_datetime(["2012-02-29"]))
    train = dev[dev.date.dt.year == 2011]
    assert climatology(train, dates)[0] == pytest.approx(train[train.month == 2].mean_temp.mean())
    with pytest.raises(ValueError):
        climatology(dev, dates)


def test_paired_blocks():
    assert block_test(np.zeros((5, 30)))["p"] == 1
    result = block_test(np.ones((2, 34)))
    assert result["low"] == result["high"] == 1
    assert result["p"] < 0.001
    with pytest.raises(ValueError):
        block_test([[np.nan]], block=1)


@pytest.mark.parametrize("h", [1, 3, 7])
def test_lead_and_embargo(dev, h):
    data = direct(dev, h)
    valid = data.iloc[900]
    assert valid.lag_1 == dev.loc[dev.date == valid.date-pd.Timedelta(days=h), "mean_temp"].item()
    fit, cal = partition(data.iloc[:900], h)
    assert len(cal) == 365
    assert (valid.date-cal.date.max()).days == (cal.date.min()-fit.date.max()).days == h
    assert valid.rolling_mean_7 == pytest.approx(dev.mean_temp.iloc[893:900].mean())


def test_interval_rank_and_replay(dev):
    assert radius(np.arange(1, 21)) == 19
    with pytest.raises(ValueError):
        radius([1, 2])
    rows = evaluate(dev)
    assert (rows.lower <= rows.prediction).all() and (rows.prediction <= rows.upper).all()
    pd.testing.assert_frame_equal(summarize(rows), pd.read_csv(REPORT / "horizons.csv", index_col=0),
                                  atol=1e-7)


def test_weather_alignment_and_transforms(dev):
    history = dev.iloc[:3]
    payload = dict(timezone="Europe/London", daily_units=dict(time="iso8601", **UNITS),
                   daily=dict(time=list(history.date), **{k: [0., 90., 180.] for k in UNITS}))
    frame, audit = validate(payload, history)
    assert audit["rows"] == 3
    features = lagged_candidates(frame, 1)
    assert features.iloc[0].isna().all()
    assert features.iloc[2].wind_sin_lag_1 == pytest.approx(1)
    assert features.iloc[2].wind_cos_lag_1 == pytest.approx(0)
    assert features.iloc[2].pressure_change_lag_1 == 90
    with pytest.raises(ValueError):
        lagged_candidates(frame, 0)
    with pytest.raises(ValueError):
        validate(payload, history.iloc[1:])
    payload["daily_units"]["pressure_msl_mean"] = "Pa"
    with pytest.raises(ValueError):
        validate(payload, history)


def test_issuance_excludes_started_dates():
    history = pd.read_csv("data/london_temperature.csv").tail(365)
    result = issue(history, datetime(2026, 1, 1, 12, tzinfo=timezone.utc))
    assert [r["target"] for r in result["forecasts"]] == ["2026-01-03", "2026-01-07"]
    with pytest.raises(ValueError):
        issue(history, datetime(2026, 1, 7, tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        issue(history, datetime(2025, 12, 31, tzinfo=timezone.utc))
