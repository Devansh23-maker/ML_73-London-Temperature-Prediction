"""Load a locally trusted model artifact and predict from observed history."""
import hashlib
import json
from pathlib import Path
import joblib
from thermocast.data import FEATURES, next_day_features


def load_run(directory):
    directory = Path(directory)
    lock = json.loads((directory / 'selection.json').read_text(encoding='utf-8'))
    path = directory / 'model.joblib'
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock['model_sha256']:
        raise ValueError('Model artifact does not match the selection record.')
    # Only load artifacts generated locally by the trusted training command.
    bundle = joblib.load(path)
    if bundle['features'] != FEATURES or lock['features'] != FEATURES or bundle['name'] != lock['model']:
        raise ValueError('Model/schema mismatch.')
    return bundle, lock


def forecast(bundle, history, target_date):
    x = next_day_features(history, target_date)
    model = bundle['model']
    estimate = float(model.predict(x)[0]) if model is not None else float(x['lag_1'].iloc[0])
    return {'date': str(target_date), 'model': bundle['name'], 'temperature_c': estimate,
            'persistence_c': float(x['lag_1'].iloc[0]), 'seasonal_naive_c': float(x['lag_365'].iloc[0]),
            'forecast_horizon_days': 1, 'status': 'conditional_on_observed_previous_day',
            'note': 'Not a live weather service; assumes input observations were available at forecast issuance.'}
