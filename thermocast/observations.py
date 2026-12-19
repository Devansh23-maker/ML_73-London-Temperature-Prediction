"""Completed London days from the gridded Open-Meteo archive."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LONDON = ZoneInfo("Europe/London")
ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
VARIABLE = "temperature_2m_mean"
DAY = timedelta(days=1)


def utcnow():
    return datetime.now(timezone.utc)


def parameters(day):
    return dict(latitude=51.5072, longitude=-0.1276, timezone=LONDON.key,
                daily=VARIABLE, models="best_match", start_date=str(day-400*DAY),
                end_date=str(day-DAY))


def parse(raw, day):
    payload = json.loads(raw)
    params = parameters(day)
    if (payload["timezone"] != LONDON.key or
            payload["daily_units"] != {"time": "iso8601", VARIABLE: "°C"}):
        raise ValueError("Unexpected timezone or units")
    for key in ("latitude", "longitude"):
        if not abs(payload[key]-params[key]) <= 0.1:
            raise ValueError("Unexpected London grid")
    dates = [str(day-i*DAY) for i in range(400, 0, -1)]
    values = payload["daily"][VARIABLE]
    if payload["daily"]["time"] != dates or not isinstance(values, list) or len(values) != len(dates):
        raise ValueError("Incomplete or unordered daily series")
    if any(v is not None and (type(v) not in (int, float) or
                              not math.isfinite(v) or not -60 <= v <= 60) for v in values):
        raise ValueError("Invalid daily temperature")
    return dict(zip(dates, values))


def fetch(day):
    params = parameters(day)
    retry = Retry(total=2, backoff_factor=1, status_forcelist=(500, 502, 503, 504),
                  respect_retry_after_header=False)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(ENDPOINT, params=params, timeout=(5, 30), allow_redirects=False)
        raw = response.content
        retrieved = utcnow()
        if response.status_code != 200 or len(raw) > 1_000_000:
            raise ValueError("Unexpected archive response")
    data = parse(raw, day)
    payload = json.loads(raw)
    metadata = dict(url=response.url, request=params, source="Open-Meteo Historical Weather API",
                    licence="https://open-meteo.com/en/license",
                    terms="https://open-meteo.com/en/terms",
                    retrieved_utc=retrieved.isoformat(), raw_sha256=sha256(raw).hexdigest(),
                    grid=[payload["latitude"], payload["longitude"]],
                    daily_sha256=sha256(json.dumps(data).encode()).hexdigest(),
                    missing=[date for date, value in data.items() if value is None])
    return metadata, raw
