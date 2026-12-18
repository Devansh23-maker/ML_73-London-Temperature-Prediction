"""Canonical data retrieval, integrity checks and causal features."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import numpy as np
import pandas as pd

DATA_URL = ('https://raw.githubusercontent.com/Devansh23-maker/'
            'ML_73-London-Temperature-Prediction/main/data/london_temperature.csv')
EXPECTED_BLOB = '9323a112949ba2ac91e3a9a8d369ab1b104f94a1'
TRAIN_END = pd.Timestamp('2022-12-31')
BENCHMARK_END = pd.Timestamp('2025-12-31')
LAGS = (1, 2, 3, 7, 14, 30, 365)
WINDOWS = (7, 30)
FEATURES = ['year', 'month', 'day', 'day_of_week', 'day_of_year', 'year_sin', 'year_cos'] + [f'lag_{n}' for n in LAGS] + [f'rolling_mean_{n}' for n in WINDOWS]


def git_blob_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def validate_history(frame):
    """Reject gaps, duplicate days, missing/nonfinite targets and non-daily dates."""
    if not {'date', 'mean_temp'}.issubset(frame.columns):
        raise ValueError('Expected date and mean_temp columns.')
    out = frame[['date', 'mean_temp']].copy()
    out['date'] = pd.to_datetime(out['date'], errors='raise')
    if out['date'].isna().any() or out['date'].dt.tz is not None or not out['date'].eq(out['date'].dt.normalize()).all():
        raise ValueError('Use timezone-free London local calendar dates, without times.')
    out['mean_temp'] = pd.to_numeric(out['mean_temp'], errors='raise')
    out = out.sort_values('date').reset_index(drop=True)
    if out.empty or not out['date'].is_unique or not out['date'].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('History must contain exactly one observation per consecutive day.')
    if not np.isfinite(out['mean_temp']).all():
        raise ValueError('Temperatures must be finite.')
    return out


def load_snapshot(path, download=False):
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'{path} missing; use --download or copy your original GitHub CSV there.')
        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()
        if git_blob_sha(raw) != EXPECTED_BLOB:
            raise ValueError('Remote CSV changed; refusing to use an unverified dataset.')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw = path.read_bytes()
    if git_blob_sha(raw) != EXPECTED_BLOB:
        # Git checkout on Windows may convert LF to CRLF. Verify canonical bytes.
        raw = raw.replace(b'\r\n', b'\n')
    if git_blob_sha(raw) != EXPECTED_BLOB:
        raise ValueError('CSV fingerprint mismatch. Use the original repository snapshot, not a new API export.')
    from io import BytesIO
    data = validate_history(pd.read_csv(BytesIO(raw)))
    if len(data) != 5844 or data.date.iloc[0] != pd.Timestamp('2010-01-01') or data.date.iloc[-1] != BENCHMARK_END:
        raise ValueError('Unexpected snapshot coverage.')
    return data, hashlib.sha256(raw).hexdigest()


def feature_frame(history):
    """Build features from strictly earlier target values, plus known calendar fields."""
    data = validate_history(history)
    d = data['date'].dt
    data['year'] = d.year
    data['month'] = d.month
    data['day'] = d.day
    data['day_of_week'] = d.dayofweek
    data['day_of_year'] = d.dayofyear
    data['year_sin'] = np.sin(2 * np.pi * data['day_of_year'] / 365.25)
    data['year_cos'] = np.cos(2 * np.pi * data['day_of_year'] / 365.25)
    for lag in LAGS:
        data[f'lag_{lag}'] = data['mean_temp'].shift(lag)
    for window in WINDOWS:
        data[f'rolling_mean_{window}'] = data['mean_temp'].shift(1).rolling(window).mean()
    return data.dropna(subset=FEATURES).reset_index(drop=True)


def next_day_features(history, forecast_date):
    """Require observations through t-1 and never accept target-day observations."""
    data = validate_history(history)
    date = pd.Timestamp(forecast_date)
    if date.tz is not None or date != date.normalize():
        raise ValueError('Forecast date must be a London local calendar date.')
    if len(data) < max(LAGS) or data.date.iloc[-1] != date - pd.Timedelta(days=1):
        raise ValueError('Provide at least 365 consecutive observed daily means ending the day before the forecast.')
    # Placeholder target is not used by any input feature.
    augmented = pd.concat([data.tail(365), pd.DataFrame({'date': [date], 'mean_temp': [0.0]})], ignore_index=True)
    return feature_frame(augmented).iloc[[-1]][FEATURES]
