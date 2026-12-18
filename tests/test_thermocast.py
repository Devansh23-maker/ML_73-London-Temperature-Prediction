import hashlib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from fastapi.testclient import TestClient
from thermocast.data import FEATURES, feature_frame, next_day_features, validate_history, load_snapshot, TRAIN_END
from thermocast.evaluation import walk_forward, summarize, select_champion, model_templates
from thermocast.train import train_run
from thermocast.predict import load_run, forecast
from backend.api import app, get_run


@pytest.fixture(scope='module')
def history():
    dates = pd.date_range('2010-01-01', '2025-12-31')
    rng = np.random.default_rng(42)
    x = np.arange(len(dates))
    return pd.DataFrame({'date': dates, 'mean_temp': 10 + 8*np.sin(2*np.pi*x/365.25) + rng.normal(0, 1.2, len(x))})


@pytest.fixture(scope='module')
def run(tmp_path_factory, history):
    path = tmp_path_factory.mktemp('run')
    lock, summary = train_run(history, 'synthetic-test-only', path, templates={'Linear Regression': LinearRegression()})
    return path, lock, summary


def test_feature_count_and_first_day(history):
    df = feature_frame(history)
    assert len(FEATURES) == 16 and len(df) == 5479
    assert df.date.iloc[0] == pd.Timestamp('2011-01-01')
    assert df.lag_365.iloc[0] == history.mean_temp.iloc[0]
    assert df.rolling_mean_7.iloc[0] == pytest.approx(history.mean_temp.iloc[358:365].mean())


def test_no_future_target_leakage(history):
    original = feature_frame(history)
    changed = history.copy()
    cutoff = pd.Timestamp('2018-06-01')
    changed.loc[changed.date.ge(cutoff), 'mean_temp'] += 1000
    altered = feature_frame(changed)
    pd.testing.assert_frame_equal(original.loc[original.date.le(cutoff), FEATURES], altered.loc[altered.date.le(cutoff), FEATURES])


def test_online_offline_feature_parity(history):
    date = pd.Timestamp('2024-02-29')
    offline = feature_frame(history).loc[lambda x: x.date.eq(date), FEATURES].reset_index(drop=True)
    online = next_day_features(history.loc[history.date.lt(date)], date).reset_index(drop=True)
    pd.testing.assert_frame_equal(offline, online, check_exact=False, atol=1e-10)


def test_reject_missing_day(history):
    with pytest.raises(ValueError, match='consecutive'):
        validate_history(history.drop(index=200))


def test_reject_duplicate_and_future_input(history):
    with pytest.raises(ValueError):
        validate_history(pd.concat([history, history.iloc[[0]]]))
    with pytest.raises(ValueError, match='day before'):
        next_day_features(history, '2025-12-31')


def test_fingerprint_rejection(tmp_path):
    p = tmp_path / 'bad.csv'
    p.write_text('date,mean_temp\n2020-01-01,12\n')
    with pytest.raises(ValueError, match='fingerprint'):
        load_snapshot(p)


def test_fold_boundaries_and_counts(history):
    dev = feature_frame(history[history.date.le(TRAIN_END)])
    results, preds, folds = walk_forward(dev, {'Linear Regression': LinearRegression()})
    assert folds.Train_Rows.tolist() == [733, 1463, 2193, 2923, 3653]
    assert folds.Validation_Rows.tolist() == [730]*5
    assert len(results) == 15 and len(preds) == 10950
    assert preds.Date.max() == TRAIN_END
    summary, improvement = summarize(results)
    assert (improvement.Persistence == 0).all()
    assert summary.Folds.eq(5).all()


def test_benchmark_excluded_from_cv(history):
    with pytest.raises(ValueError, match='development'):
        walk_forward(feature_frame(history), {'Linear Regression': LinearRegression()})


def test_selection_fallback():
    summary = pd.DataFrame({'Model':['Persistence','Linear Regression'], 'Mean_MAE':[1.0, 1.1], 'Improvement_Percent':[0,-10], 'Folds_Beating_Persistence':[0,1]})
    assert select_champion(summary, model_templates()).Model == 'Persistence'


def test_training_artifact_and_forecast(run, history):
    path, lock, _ = run
    bundle, loaded = load_run(path)
    assert lock == loaded
    assert lock['benchmark_used_for_selection'] is False
    assert hashlib.sha256((path/'model.joblib').read_bytes()).hexdigest() == lock['model_sha256']
    assert (path/'historical_benchmark.csv').exists()
    result = forecast(bundle, history, '2026-01-01')
    assert np.isfinite(result['temperature_c']) and result['forecast_horizon_days'] == 1
    assert result['persistence_c'] == history.mean_temp.iloc[-1]
    with pytest.raises(ValueError, match='empty'):
        train_run(history, 'synthetic-test-only', path)


def test_api(run, history, monkeypatch):
    path, lock, _ = run
    monkeypatch.setenv('THERMOCAST_RUN', str(path))
    get_run.cache_clear()
    client = TestClient(app)
    assert client.get('/health').json()['model'] == lock['model']
    assert client.get('/model').status_code == 200
    rows = [{'date': str(r.date.date()), 'mean_temp': r.mean_temp} for r in history.tail(365).itertuples()]
    payload = {'forecast_date':'2026-01-01', 'history': rows}
    assert client.post('/predict', json=payload).status_code == 200
    assert client.post('/predict', json={**payload, 'forecast_date':'2026-01-02'}).status_code == 422
    assert client.post('/predict', json={**payload, 'history': rows[:3]}).status_code == 422


def test_tampered_model(run, tmp_path):
    import shutil
    path, _, _ = run
    other = tmp_path/'other'
    shutil.copytree(path, other)
    with (other/'model.joblib').open('ab') as f:
        f.write(b'x')
    with pytest.raises(ValueError, match='does not match'):
        load_run(other)
