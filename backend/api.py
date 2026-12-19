"""FastAPI service. uvicorn backend.api:app --port 8000"""
from datetime import date
from pathlib import Path
from functools import lru_cache
import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from backend.schemas import ForecastRequest
from thermocast.predict import load_run, forecast

app = FastAPI(title='ThermoCast V2', version='2.0.0', description='Conditional London daily mean temperature prediction; not live meteorology.')


@lru_cache(maxsize=2)
def get_run(directory):
    return load_run(directory)


def current_run():
    try:
        return get_run(os.environ.get('THERMOCAST_RUN', 'artifacts/advanced_gb_v2'))
    except (OSError, ValueError, KeyError) as e:
        raise HTTPException(status_code=503, detail='Model unavailable. Train a trusted local run first.') from e


@app.get('/health')
def health():
    _, lock = current_run()
    return {'status': 'ready', 'model': lock['model'], 'live_weather': False}


@app.get('/model')
def model_info():
    _, lock = current_run()
    return lock


@app.post('/predict')
def predict(request: ForecastRequest):
    bundle, _ = current_run()
    history = pd.DataFrame([item.model_dump() for item in request.history])
    try:
        return forecast(bundle, history, request.forecast_date)
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
