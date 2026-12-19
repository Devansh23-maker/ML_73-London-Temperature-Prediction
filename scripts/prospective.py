"""Manual research ledger. Only issue for London dates strictly in the future."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import argparse
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from thermocast.data import TRAIN_END, feature_frame, validate_history
from thermocast.horizons import HORIZONS, direct, partition, radius
from thermocast.research import REFERENCE, development, estimator, GROUPS


def frozen_models():
    """Same development-only recipe for the manual and V4 ledgers."""
    dev, digest = development()
    models = {}
    for h in HORIZONS:
        fit, cal = partition(direct(dev, h), h)
        group, scaled, alpha = REFERENCE
        cols = GROUPS[group]
        model = estimator(scaled, alpha).fit(fit[cols], fit.mean_temp)
        q = float(radius(cal.mean_temp - model.predict(cal[cols])))
        params = [h, cols, model.coef_.tolist(), float(model.intercept_), q]
        model_id = sha256(json.dumps(params).encode()).hexdigest()
        models[h] = model, cols, q, model_id
    return models, digest


def issue(history, now, *, frozen=None):
    if now.utcoffset() is None:
        raise ValueError("Timezone required")
    now = now.astimezone(timezone.utc)
    today = pd.Timestamp(now.astimezone(ZoneInfo("Europe/London")).date())
    history = validate_history(history)
    origin = history.date.iloc[-1]
    if len(history) < 365 or origin >= today or origin < TRAIN_END:
        raise ValueError("Require at least 365 complete past London days")
    models, digest = frozen or frozen_models()
    records = []
    for h in HORIZONS:
        target = origin + pd.Timedelta(days=h)
        if target <= today:
            continue
        # Placeholders supply calendar dates only. Shifted observations stop at origin.
        future = pd.DataFrame(dict(date=pd.date_range(origin, periods=h+1)[1:], mean_temp=0.0))
        inputs = direct(feature_frame(pd.concat([history.tail(365), future])), h).tail(1)
        model, cols, q, model_id = models[h]
        point = float(model.predict(inputs[cols])[0])
        records.append(dict(target=str(target.date()), lead_from_observation=h,
                            model_sha256=model_id, prediction=point, lower=point-q, upper=point+q,
                            persistence=float(history.mean_temp.iloc[-1])))
    if not records:
        raise ValueError("No future targets available")
    return dict(issued_at=now.isoformat(), origin=str(origin.date()), development_sha256=digest,
                model=str(REFERENCE), forecasts=records)


def available(raw, now):
    frame = pd.read_csv(BytesIO(raw))
    if "available_at" not in frame or now.utcoffset() is None:
        raise ValueError("Require release timestamps and aware clock")
    releases = frame.available_at.map(pd.Timestamp)
    if not all(pd.notna(x) and x.utcoffset() is not None for x in releases):
        raise ValueError("Timestamp missing or naive")
    times = pd.to_datetime(releases, utc=True)
    complete = (pd.to_datetime(frame.date) + pd.Timedelta(days=1)).dt.tz_localize("Europe/London")
    if (times < complete).any() or (times > now).any():
        raise ValueError("Observation incomplete or unavailable")
    return validate_history(frame)


@contextmanager
def ledger_lock(path):
    """Cross-platform exclusive lock for the forecast ledger."""
    lock_path = path.with_name(path.name + ".lock")

    with lock_path.open("a+b") as lock:
        lock.seek(0)

        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def record(raw, path, now, reconcile=False):
    """Append a whole batch under a cross-platform lock."""

    history = available(raw, now)
    digest = sha256(raw).hexdigest()
    with ledger_lock(path), path.open("a+", encoding="utf8") as log:
        log.seek(0)
        events = [json.loads(line) for line in log]
        issued = {e["origin"]: e for e in events if "forecasts" in e}
        if reconcile:
            seen = {(r["origin"], r["target"]) for e in events for r in e.get("scores", [])}
            actual = dict(zip(history.date.dt.strftime("%Y-%m-%d"), history.mean_temp))
            scores = []
            for origin, event in issued.items():
                for f in event["forecasts"]:
                    target = f["target"]
                    if (origin, target) in seen or target not in actual:
                        continue
                    y = actual[target]
                    error = f["prediction"] - y
                    scores.append(dict(origin=origin, target=target, actual=y, error=error,
                                       absolute_error=abs(error), squared_error=error**2,
                                       persistence_error=abs(f["persistence"]-y),
                                       covered=f["lower"] <= y <= f["upper"]))
            if not scores:
                return None
            result = dict(reconciled_at=now.astimezone(timezone.utc).isoformat(), scores=scores)
        else:
            result = issue(history, now)
            if result["origin"] in issued:
                raise ValueError("Duplicate forecast origin")
        result.update(input_sha256=digest, commit=os.getenv("GITHUB_SHA"))
        log.write(json.dumps(result, allow_nan=False) + "\n")
        log.flush()
        os.fsync(log.fileno())
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["issue", "reconcile"])
    parser.add_argument("--input", type=Path, default=Path("data/prospective.csv"))
    parser.add_argument("--ledger", type=Path, default=Path("data/prospective.jsonl"))
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = record(raw, args.ledger, datetime.now(timezone.utc), args.mode == "reconcile")
    print(json.dumps(result) if result else "No new observations to score")
