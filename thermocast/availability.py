"""Historical sensitivity to assumed observation availability."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from scripts.weather_v3 import validate, lagged_candidates
from thermocast.data import load_snapshot
from thermocast.research import development, estimator


LAGS = (1, 2, 3, 5, 6, 7)

CORE = [
    "year_sin", "year_cos", "latest_temp",
    "previous_temp", "mean_7"
]


def build_inputs(dev, history, weather, weather_lag, temperature_lag):
    if weather_lag < 1 or temperature_lag < 1:
        raise ValueError("Availability lags must be positive")

    observed = history.set_index("date").mean_temp

    frame = dev[
        ["date", "mean_temp", "year_sin", "year_cos"]
    ].copy()

    features = {
        "latest_temp": observed.shift(temperature_lag),
        "previous_temp": observed.shift(temperature_lag + 1),
        "mean_7": observed.shift(temperature_lag).rolling(7).mean()
    }

    for name, values in features.items():
        frame[name] = values.reindex(frame.date).to_numpy()

    extra = lagged_candidates(weather, weather_lag)
    extra.index = weather.date

    frame = frame.join(extra, on="date", validate="one_to_one")
    columns = CORE + list(extra.columns)

    if not np.isfinite(frame[columns]).all().all():
        raise ValueError("Missing or invalid predictors")

    return frame, columns


def fit_model(train, columns, gap):
    alphas = (0.1, 10, 100)
    scores = []

    for alpha in alphas:
        losses = []

        for i, j in TimeSeriesSplit(3, gap=gap).split(train):
            model = estimator(True, alpha)

            model.fit(
                train.iloc[i][columns],
                train.iloc[i].mean_temp
            )

            predictions = model.predict(train.iloc[j][columns])
            actual = train.iloc[j].mean_temp.to_numpy()

            losses.append(np.abs(predictions - actual).mean())

        scores.append(np.mean(losses))

    model = estimator(True, alphas[np.argmin(scores)])

    return model.fit(train[columns], train.mean_temp)


def evaluate(dev, history, weather, weather_lag, temperature_lag):
    frame, columns = build_inputs(
        dev, history, weather, weather_lag, temperature_lag
    )

    results = []

    for fold, (i, j) in enumerate(
        TimeSeriesSplit(5).split(frame), 1
    ):
        i = i[i <= j[0] - temperature_lag]

        train = frame.iloc[i]
        valid = frame.iloc[j]

        actual = valid.mean_temp.to_numpy()

        compact = fit_model(train, CORE, temperature_lag - 1)
        full = fit_model(train, columns, temperature_lag - 1)

        predictions = {
            "persistence": valid.latest_temp.to_numpy(),
            "compact": compact.predict(valid[CORE]),
            "weather_ridge": full.predict(valid[columns])
        }

        results.append({
            "weather_lag": weather_lag,
            "temperature_lag": temperature_lag,
            "fold": fold,
            "days": len(valid),
            **{
                name: np.abs(values - actual).mean()
                for name, values in predictions.items()
            }
        })

    return pd.DataFrame(results)


def run(archive, output):
    if output.exists():
        raise ValueError("Output already exists")

    raw = archive.read_bytes()

    history, digest = load_snapshot("data/london_temperature.csv")
    weather, audit = validate(json.loads(raw), history)
    dev, _ = development()

    normalized = hashlib.sha256(
        weather.to_csv(
            index=False, lineterminator="\n"
        ).encode()
    ).hexdigest()

    prior = pd.read_csv(
        "reports/v3/nested.csv", parse_dates=["date"]
    )

    dates = pd.concat(
        [
            dev.iloc[j].date
            for _, j in TimeSeriesSplit(5).split(dev)
        ],
        ignore_index=True
    )

    if not dates.equals(prior.date) or len(dates) != 3650:
        raise ValueError("Unexpected validation boundaries")

    scenarios = [(lag, 1) for lag in LAGS]
    scenarios += [(lag, lag) for lag in LAGS if lag != 1]

    folds = pd.concat(
        [
            evaluate(dev, history, weather, w, t)
            for w, t in scenarios
        ],
        ignore_index=True
    )

    summary = folds.groupby(
        ["weather_lag", "temperature_lag"]
    )[["persistence", "compact", "weather_ridge"]].mean()

    summary["weather_gain_pct"] = 100 * (
        1 - summary.weather_ridge / summary.persistence
    )

    summary["gain_over_compact"] = (
        summary.compact - summary.weather_ridge
    )

    output.mkdir(parents=True, exist_ok=False)

    summary.to_csv(
        output / "summary.csv", float_format="%.10f"
    )

    folds.to_csv(
        output / "folds.csv",
        index=False,
        float_format="%.10f"
    )

    meta = {
        "dataset_sha256": digest,
        "raw_archive_sha256": hashlib.sha256(raw).hexdigest(),
        "normalized_archive_sha256": normalized,
        "audit": audit,
        "source": "Open-Meteo Historical Weather API",
        "license": "CC BY 4.0",
        "interpretation": (
            "Simulated availability assumptions, not verified "
            "historical publication timestamps."
        )
    }

    (output / "source.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8"
    )

    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.output)
