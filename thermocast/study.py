"""One-day historical simulations. No serving artifacts or retrospective labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from scripts.weather_v3 import PARAMS, URL, lagged_candidates, validate
from thermocast.data import TRAIN_END, load_snapshot
from thermocast.inference import block_test, climatology
from thermocast.research import GROUPS, REFERENCE, development, estimator, predict

REPORT = Path("reports/v3.1")
COMPACT = GROUPS["compact"]


def daily_normal(train, dates):
    """Use month/day keys to keep March aligned across leap years."""
    if train.date.max() >= dates.min():
        raise ValueError("Overlapping dates")
    means = train.mean_temp.groupby(train.date.dt.strftime("%m-%d")).mean()
    if "02-29" not in means and {"02-28", "03-01"} <= set(means.index):
        means.loc["02-29"] = (means["02-28"] + means["03-01"]) / 2
    result = dates.dt.strftime("%m-%d").map(means)
    if result.isna().any():
        raise ValueError("Incomplete training calendar")
    return result


def dm(gains, bandwidth=14):
    """Two-sided DM on consecutive daily absolute-loss differences, h=1."""
    d = np.asarray(gains, dtype=float)
    n = len(d)
    if d.ndim != 1 or not np.isfinite(d).all() or not 0 <= bandwidth < n:
        raise ValueError("Invalid loss series or bandwidth")
    z = d - d.mean()
    variance = z @ z / n
    for k in range(1, bandwidth + 1):
        variance += 2 * (1 - k / (bandwidth + 1)) * (z[k:] @ z[:-k]) / n
    if variance <= 0 or np.ptp(d) == 0:
        return np.nan, np.nan
    stat = d.mean() * np.sqrt((n - 1) / variance)
    return stat, 2 * t.sf(abs(stat), n - 1)


def inputs(archive):
    dev, digest = development()
    history, _ = load_snapshot("data/london_temperature.csv")
    meta = dict(dataset_sha256=digest)
    if archive:
        raw = archive.read_bytes()
        payload = json.loads(raw)
        weather, audit = validate(payload, history)
        if (abs(payload["latitude"] - PARAMS["latitude"]) > .1 or
                abs(payload["longitude"] - PARAMS["longitude"]) > .1 or
                audit["max_abs_delta"] > .11):
            raise ValueError("Review changed London grid or temperature alignment")
        meta.update(raw_sha256=sha256(raw).hexdigest(), audit=audit,
                    request=PARAMS, endpoint=URL, license_status="Unverified",
                    source="Open-Meteo Historical Weather API, London, historical only",
                    daily_sha256=sha256(weather.to_csv(index=False).encode()).hexdigest())
        extra = lagged_candidates(weather, 1)
        extra.index = weather.date
    else:
        original = pd.read_csv("data/london_temperature.csv", parse_dates=["date"])
        extra = original.set_index("date").loc[:TRAIN_END, ["min_temp", "max_temp"]].shift().add_suffix("_lag_1")
    frame = dev.join(extra, on="date", validate="one_to_one")
    if not np.isfinite(frame[extra.columns]).all().all():
        raise ValueError("Missing predictors")
    return frame, list(extra), meta


def tune(train, cols, boosting):
    x, y = train[cols].to_numpy(), train.mean_temp.to_numpy()
    candidates = ([GradientBoostingRegressor(n_estimators=60, max_depth=k, random_state=73)
                   for k in (1, 2)] if boosting else [estimator(True, a) for a in (0.1, 10, 100)])
    scores = []
    for model in candidates:
        losses = []
        for i, j in TimeSeriesSplit(3).split(x):
            losses.append(np.abs(model.fit(x[i], y[i]).predict(x[j]) - y[j]).mean())
        scores.append(np.mean(losses))
    return candidates[np.argmin(scores)].fit(x, y)


def evaluate(frame, extra):
    if frame.date.max() > TRAIN_END or not frame.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected consecutive development days")
    groups = dict(compact=COMPACT, multivariate=COMPACT + extra, boosting=COMPACT + extra)
    if "pressure_change_lag_1" in extra:
        for name in ["pressure", "wind", "temperature", "cloud", "precipitation", "shortwave"]:
            groups["drop_" + name] = COMPACT + [c for c in extra if not c.startswith(name)]
    rows, fits = [], []
    for fold, (i, j) in enumerate(TimeSeriesSplit(5).split(frame), 1):
        train, valid = frame.iloc[i], frame.iloc[j]
        part = pd.DataFrame(dict(date=valid.date, actual=valid.mean_temp, fold=fold,
                                 persistence=valid.lag_1, monthly=climatology(train, valid.date),
                                 daily=daily_normal(train, valid.date), v2=predict(train, valid, REFERENCE)))
        for name, cols in groups.items():
            model = tune(train, cols, name == "boosting")
            part[name] = model.predict(valid[cols].to_numpy())
            if name == "boosting":
                fits.append(dict(fold=fold, model=name, depth=model.max_depth))
            else:
                for feature, coef, scale in zip(cols, model[1].coef_, model[0].scale_):
                    fits.append(dict(fold=fold, model=name, alpha=model[1].alpha, feature=feature,
                                     per_sd=coef, per_unit=coef/scale))
        rows.append(part)
    return pd.concat(rows), pd.DataFrame(fits)


def summarize(rows):
    err = rows.iloc[:, 3:].sub(rows.actual, axis=0)
    seasons = (rows.date.dt.month % 12 // 3).map(dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    metrics, comparisons = [], []
    for season in ["all", "DJF", "MAM", "JJA", "SON"]:
        part = err if season == "all" else err[seasons == season]
        for name, e in part.items():
            metrics.append(dict(season=season, model=name, days=len(e), mae=e.abs().mean(),
                                rmse=np.sqrt((e**2).mean()),
                                skill_pct=100*(1-e.abs().mean()/part.persistence.abs().mean())))
    for baseline in ["persistence", "monthly", "daily", "v2", "compact", "multivariate"]:
        for model in err:
            if model == baseline or (model.startswith("drop_") and baseline != "multivariate"):
                continue
            d = err[baseline].abs() - err[model].abs()
            stat, p = dm(d)
            blocks = np.stack([v.to_numpy() for _, v in d.groupby(rows.fold)])
            comparisons.append(dict(baseline=baseline, model=model, dm=stat, dm_p=p,
                                    **block_test(blocks)))
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def run(archive=None):
    frame, extra, meta = inputs(archive)
    rows, fits = evaluate(frame, extra)
    prior = pd.read_csv("reports/v3/nested.csv", parse_dates=["date"])
    if not np.array_equal(prior.date, rows.date) or not np.allclose(prior.actual, rows.actual):
        raise ValueError("Misaligned V3 predictions")
    rows["v3_selected"] = prior.selected.to_numpy()
    metrics, comparisons = summarize(rows)
    folds = rows.iloc[:, 3:].sub(rows.actual, axis=0).abs().groupby(rows.fold).mean().reset_index()
    out = REPORT / ("weather" if archive else "core")
    out.mkdir(parents=True, exist_ok=True)
    (out / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name, table in dict(folds=folds, metrics=metrics, comparisons=comparisons, fits=fits).items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    print(metrics.query("season == 'all'"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    run(parser.parse_args().archive)
