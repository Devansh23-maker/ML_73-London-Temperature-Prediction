"""V4 production entry point. No supplied dates, files or hindcast mode."""
import argparse
from datetime import date, datetime, time, timezone
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import pandas as pd

from scripts.prospective import frozen_models, issue
from thermocast import ledger, observations
from thermocast.horizons import HORIZONS
from thermocast.observations import DAY, LONDON, utcnow

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/v4-protocol.md"


def manifest(frozen):
    models, digest = frozen
    root = PROTOCOL.parents[1]
    sources = ("scripts/prospective.py", "thermocast/prospective.py", "thermocast/data.py",
               "thermocast/horizons.py", "thermocast/research.py", "thermocast/observations.py",
               "thermocast/ledger.py")
    code = sha256(json.dumps([(root / name).read_text(encoding="utf8") for name in sources]).encode())
    return dict(code_sha256=code.hexdigest(), day="manifest", cohort="V4.0-live", development_sha256=digest,
                protocol_sha256=sha256(PROTOCOL.read_text(encoding="utf8").encode()).hexdigest(),
                models={str(h): model[-1] for h, model in models.items()})


def midnight(day):
    return datetime.combine(day, time.min, LONDON).astimezone(timezone.utc)


def index(events):
    forecasts, scores = {}, {}
    for event in events:
        for f in event["forecasts"]:
            key = event["origin"], f["target"]
            if key in forecasts:
                raise ValueError("Duplicate forecast")
            forecasts[key] = f
        for s in event["scores"]:
            key = s["origin"], s["target"]
            if key not in forecasts or key in scores:
                raise ValueError("Unpaired or duplicate score")
            scores[key] = s
    return forecasts, scores


def prepare(events, values, day, frozen):
    forecasts, scored = index(events)
    scores = []
    for key in forecasts.keys() - scored.keys():
        origin, target = key
        if values.get(target) is not None:
            scores.append(dict(origin=origin, target=target, actual=values[target]))
    result = dict(day=str(day), scores=sorted(scores, key=lambda s: (s["target"], s["origin"])),
                  forecasts=[], origin=None)
    known = [d for d, v in values.items() if v is not None]
    if not known:
        return dict(result, skip="no observations")
    origin = date.fromisoformat(max(known))
    if any(event["origin"] and event["origin"] >= str(origin) for event in events):
        return dict(result, skip="origin already used or regressed")
    if origin + max(HORIZONS)*DAY <= day:
        return dict(result, skip="no future targets")
    dates = [str(origin-i*DAY) for i in reversed(range(365))]
    if any(values.get(d) is None for d in dates):
        return dict(result, skip="incomplete history")
    history = pd.DataFrame(dict(date=dates, mean_temp=[values[d] for d in dates]))
    batch = issue(history, utcnow(), frozen=frozen)
    result.update(origin=batch["origin"], forecasts=batch["forecasts"])
    return result


def check_window(now, day):
    if now.hour != 12 or now.astimezone(LONDON).date() != day:
        raise ValueError("Outside 12:00–12:59 UTC issuance window")


def cycle(path):
    with ledger.connect(path, write=True) as db:
        header, *events = ledger.verify(db)
        start = utcnow()
        day = start.astimezone(LONDON).date()
        check_window(start, day)
        if events and events[-1]["day"] >= str(day):
            raise ValueError("Duplicate day or clock rollback")
        frozen = frozen_models()
        if manifest(frozen) != header:
            raise ValueError("Protocol, data or model drift")
        snapshot, raw = observations.fetch(day)
        values = observations.parse(raw, day)
        event = prepare(events, values, day, frozen)
        if events:
            previous = db.execute("SELECT raw FROM events ORDER BY seq DESC LIMIT 1").fetchone()[0]
            old = observations.parse(previous, date.fromisoformat(events[-1]["day"]))
            snapshot["revised_dates"] = [d for d, v in values.items()
                                         if v is not None and old.get(d) not in (None, v)]
        stamp = utcnow()
        check_window(stamp, day)
        if not start <= datetime.fromisoformat(snapshot["retrieved_utc"]) <= stamp:
            raise ValueError("Invalid retrieval clock")
        event.update(snapshot=snapshot, recorded_utc=stamp.isoformat())
        if event["forecasts"]:
            event["issued_at"] = stamp.isoformat()
        for forecast in event["forecasts"]:
            delta = midnight(date.fromisoformat(forecast["target"])) - stamp
            if delta.total_seconds() <= 0:
                raise ValueError("Target has started")
            forecast["lead_hours"] = delta.total_seconds()/3600
        issued = {f["lead_from_observation"] for f in event["forecasts"]}
        event["excluded_leads"] = [h for h in HORIZONS if h not in issued]
        ledger.append(db, str(day), event, raw)
    return event


def summarize(events, now):
    forecasts, scored = index(events)
    rows = []
    for h in HORIZONS:
        group = {k: f for k, f in forecasts.items() if f["lead_from_observation"] == h}
        errors, baseline, covered, missing = [], [], [], []
        for key, f in group.items():
            if key in scored:
                actual = scored[key]["actual"]
                errors.append(f["prediction"] - actual)
                baseline.append(f["persistence"] - actual)
                covered.append(f["lower"] <= actual <= f["upper"])
            elif midnight(date.fromisoformat(key[1])+DAY) <= now:
                missing.append(key[1])
        n = len(errors)
        hours = [f["lead_hours"] for f in group.values()]
        excluded = sum(h in event.get("excluded_leads", []) for event in events)
        row = dict(days=h, excluded=excluded, issued=len(group), scored=n, pending=len(group)-n-len(missing),
                   missing=len(missing), missing_dates=missing,
                   min_hours=min(hours, default=None), max_hours=max(hours, default=None))
        if n:
            for prefix, values in [("", errors), ("persistence_", baseline)]:
                row[prefix+"mae"] = sum(map(abs, values))/n
                row[prefix+"rmse"] = sqrt(sum(x*x for x in values)/n)
            row.update(gain=row["persistence_mae"]-row["mae"], coverage=sum(covered)/n)
        rows.append(row)
    return rows


def report(path):
    with ledger.connect(path) as db:
        header, *events = ledger.verify(db)
        if header["cohort"] != "V4.0-live" or header["protocol_sha256"] != sha256(
                PROTOCOL.read_text(encoding="utf8").encode()).hexdigest():
            raise ValueError("Unknown cohort or protocol")
        head = db.execute("SELECT head FROM checkpoint").fetchone()[0]
    now = utcnow()
    rows = summarize(events, now)
    first = date.fromisoformat(events[0]["day"]) if events else None
    primary = rows[-1]
    elapsed = (now.date()-first).days if first else 0
    ready = (elapsed >= 365 and primary["scored"] >= 100 and
             primary["scored"] >= .9*(primary["scored"]+primary["missing"]))
    expected = elapsed + int(now.hour >= 13)
    live_source = all(e["snapshot"]["url"].startswith(observations.ENDPOINT+"?") for e in events)
    return dict(head=head, live_source=live_source, cycles=len(events), review_ready=ready, leads=rows,
                missed_cycles=max(0, expected-sum(e["day"] < str(now.date()) or now.hour >= 13
                                                  for e in events)) if events else 0,
                skipped=[(e["day"], e["skip"]) for e in events if "skip" in e],
                latest=events[-1] if events else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "cycle", "report", "backup"])
    parser.add_argument("database", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.command == "backup":
        if not args.destination:
            parser.error("backup requires --destination")
        try:
            ledger.backup(args.database, args.destination)
        except FileExistsError:
            parser.error(f"backup destination already exists: {args.destination}")
        print(json.dumps(report(args.destination), indent=2))
        return
    if args.command == "init":
        ledger.initialize(args.database, manifest(frozen_models()))
    elif args.command == "cycle":
        cycle(args.database)
    print(json.dumps(report(args.database), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
