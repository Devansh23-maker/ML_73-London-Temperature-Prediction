from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from thermocast import regularization as study
from thermocast.evaluation import dm
from thermocast.pipeline import run_pipeline

REPORT = Path("reports/v3.2")


def test_nested_replay_and_origin_boundaries(monkeypatch):
    frame, _ = study.development()
    fitted = []
    original = study.fit

    def capture(train, alpha):
        model = original(train, alpha)
        fitted.append((train.date.max(), alpha))
        np.testing.assert_allclose(model[0].mean_, train[study.COLUMNS].mean(), atol=1e-12)
        return model

    monkeypatch.setattr(study, "fit", capture)
    rows, search, weights = study.evaluate(frame)
    assert rows.groupby("horizon").size().tolist() == [3650]*3
    for (h, fold), part in rows.groupby(["horizon", "fold"]):
        assert (part.target - part.origin == pd.Timedelta(days=h)).all()
        np.testing.assert_array_equal(part.persistence, frame.set_index("date").loc[part.origin].mean_temp)
        scores = search.query("fold == @fold and horizon == @h")
        assert scores.train_end.max() == part.origin.min()
        # Three equal validation blocks end at the last outer training label.
        train_days = (part.origin.min() - frame.date.min()).days + 2 - h
        for remaining in (3, 2, 1):
            inner = fitted[:len(study.GRID)]
            del fitted[:len(study.GRID)]
            start = part.origin.min() - pd.Timedelta(days=remaining * (train_days // 4) - 1)
            assert all(end == start - pd.Timedelta(days=h) for end, _ in inner)
        assert fitted.pop(0) == (part.origin.min(), None)
        for grid in [study.TINY, study.GRID]:
            best = scores[scores.alpha.isin(grid)].nsmallest(1, "mae").iloc[0]
            assert fitted.pop(0) == (part.origin.min(), best.alpha)
    assert not fitted
    np.testing.assert_allclose(weights.per_unit * weights.training_sd, weights.per_sd)
    assert "p_value" not in study.summarize(rows)
    pd.testing.assert_frame_equal(study.summarize(rows, True), pd.read_csv(REPORT / "summary.csv"),
                                  atol=1e-8, rtol=1e-5)


def test_development_only():
    frame, _ = study.development()
    frame.loc[frame.index[-1], "date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="Development"):
        study.evaluate(frame)


def test_dm_horizon_adjustment_and_alignment():
    d = np.arange(20.)
    stat, p = dm(d)
    longer, _ = dm(d, horizon=7)
    assert longer == pytest.approx(stat * np.sqrt(13*14/(20*19)))
    assert dm(-d) == pytest.approx((-stat, p))
    assert np.isnan(dm(np.ones(20))).all()
    with pytest.raises(ValueError):
        dm(d, horizon=7, bandwidth=5)
    rows = pd.read_csv(REPORT / "forecasts.csv", parse_dates=["target"])
    with pytest.raises(ValueError, match="consecutive"):
        study.summarize(rows.drop(2), True)


def test_pipeline_dm_is_optional(tmp_path):
    locks = []
    for enabled in [False, True]:
        out = tmp_path / str(enabled)
        lock, _ = run_pipeline("data/london_temperature.csv", out, benchmark=False,
                               templates={"ols": LinearRegression()}, dm_test=enabled)
        locks.append(lock)
        assert (out / "dm.csv").exists() == enabled
    assert locks[0] == locks[1]
    result = pd.read_csv(out / "dm.csv")
    assert set(result.model) == {"Seasonal Naive", "ols"}
    assert result.p_value.between(0, 1).all()


def test_chart_model_switch():
    at = AppTest.from_function(render_panel, default_timeout=30).run()
    assert not at.exception
    at.selectbox[0].set_value("tiny").run()
    assert not at.exception
    assert len(at.get("vega_lite_chart")) == 2


def render_panel():
    from frontend.research import regularization_panel
    regularization_panel()
