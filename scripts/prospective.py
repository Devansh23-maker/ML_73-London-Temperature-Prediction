"""Manual research ledger. Only issue for London dates strictly in the future."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from thermocast.data import feature_frame, validate_history
from thermocast.horizons import HORIZONS, direct, partition, radius
from thermocast.research import REFERENCE, development, predict


def issue(history, now):
    today = pd.Timestamp(now.astimezone(ZoneInfo("Europe/London")).date())
    history = validate_history(history)
    origin = history.date.iloc[-1]
    if len(history) < 365 or origin >= today:
        raise ValueError("Require at least 365 complete past London days")
    dev, digest = development()
    records = []
    for h in HORIZONS:
        target = origin + pd.Timedelta(days=h)
        if target <= today:
            continue
        # Placeholders supply calendar dates only. Shifted observations stop at origin.
        future = pd.DataFrame(dict(date=pd.date_range(origin, periods=h+1)[1:], mean_temp=0.0))
        inputs = direct(feature_frame(pd.concat([history.tail(365), future])), h).tail(1)
        fit, cal = partition(direct(dev, h), h)
        q = radius(cal.mean_temp - predict(fit, cal, REFERENCE))
        point = float(predict(fit, inputs, REFERENCE)[0])
        records.append(dict(target=str(target.date()), lead_from_observation=h,
                            prediction=point, lower=point-q, upper=point+q,
                            persistence=float(history.mean_temp.iloc[-1])))
    if not records:
        raise ValueError("No future targets available")
    return dict(issued_at=now.isoformat(), origin=str(origin.date()), development_sha256=digest,
                model=str(REFERENCE), forecasts=records)


if __name__ == "__main__":
    path = Path("data/prospective.csv")
    history = pd.read_csv(path)
    result = issue(history, datetime.now(timezone.utc))
    result.update(input_sha256=sha256(path.read_bytes()).hexdigest(), commit=os.getenv("GITHUB_SHA"))
    with Path("issuance.json").open("x") as output:
        json.dump(result, output, indent=2)
