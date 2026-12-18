"""Fetch a separate historical snapshot for alignment review only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from thermocast.data import TRAIN_END, load_snapshot

URL = "https://archive-api.open-meteo.com/v1/archive"
UNITS = dict(pressure_msl_mean="hPa", wind_speed_10m_mean="km/h",
             precipitation_sum="mm", cloud_cover_mean="%", shortwave_radiation_sum="MJ/m²",
             temperature_2m_mean="°C", temperature_2m_min="°C", temperature_2m_max="°C",
             wind_direction_10m_dominant="°")
PARAMS = dict(latitude=51.5072, longitude=-0.1276, start_date="2010-01-01",
              end_date="2022-12-31", timezone="Europe/London", daily=",".join(UNITS))


def validate(payload, history):
    if payload["timezone"] != PARAMS["timezone"] or payload["daily_units"] != dict(time="iso8601", **UNITS):
        raise ValueError("Unexpected timezone or units")
    frame = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    frame.date = pd.to_datetime(frame.date)
    expected = history.loc[history.date <= TRAIN_END].reset_index(drop=True)
    if not frame.date.equals(expected.date) or not np.isfinite(frame[list(UNITS)]).all().all():
        raise ValueError("Incomplete or misaligned archive")
    delta = (frame.temperature_2m_mean - expected.mean_temp).abs()
    return frame, dict(rows=len(frame), mismatches=int((delta > 1e-8).sum()),
                       mean_abs_delta=delta.mean(), max_abs_delta=delta.max())


def save(raw, url, fetched, destination):
    payload = json.loads(raw)
    history, digest = load_snapshot("data/london_temperature.csv")
    frame, audit = validate(payload, history)
    meta = {k: v for k, v in payload.items() if k != "daily"}
    meta.update(source="Open-Meteo Historical Weather API", url=url, retrieved_utc=fetched,
                terms="https://open-meteo.com/en/terms", license_status="Verify before sharing",
                raw_sha256=hashlib.sha256(raw).hexdigest(), reference_sha256=digest, audit=audit)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "response.json").write_bytes(raw)
    frame.to_csv(destination / "daily.csv", index=False)
    lagged_candidates(frame, 1).to_csv(destination / "candidates.csv", index=False)
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(audit)


def lagged_candidates(frame, lag):
    """Offline transformations only. A date lag alone cannot prove availability."""
    if lag < 1 or not frame.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Require positive lag and complete daily dates")
    values = frame[list(UNITS)].copy()
    theta = np.deg2rad(values.pop("wind_direction_10m_dominant"))
    values["wind_sin"] = np.sin(theta)
    values["wind_cos"] = np.cos(theta)
    values["pressure_change"] = values.pressure_msl_mean.diff()
    return values.shift(lag).add_suffix(f"_lag_{lag}")


if __name__ == "__main__":
    response = requests.get(URL, params=PARAMS, timeout=60)
    response.raise_for_status()
    save(response.content, response.url, datetime.now(timezone.utc).isoformat(), Path("data/weather_v3_wind"))
