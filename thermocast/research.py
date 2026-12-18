"""Development-only Ridge experiments. No model serialization or deployment."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thermocast.data import FEATURES, TRAIN_END, feature_frame, load_snapshot

REPORT = Path("reports/v3")
GROUPS = {
    "full": FEATURES,
    "no_weekday": [f for f in FEATURES if f != "day_of_week"],
    "no_annual_lag": [f for f in FEATURES if f != "lag_365"],
    "no_rolling": [f for f in FEATURES if not f.startswith("rolling")],
    "cyclic_lags": FEATURES[5:],
    "compact": ["year_sin", "year_cos", "lag_1", "lag_2", "rolling_mean_7"],
}
GRID = list(product(GROUPS, [False, True], [0.001, 0.01, 0.1, 1, 10, 100, 300, 1000]))
REFERENCE = ("full", False, 100)


def development():
    raw, fingerprint = load_snapshot("data/london_temperature.csv")
    return feature_frame(raw.loc[raw.date <= TRAIN_END]), fingerprint


def estimator(scaled, alpha):
    ridge = Ridge(alpha=alpha)
    return make_pipeline(StandardScaler(), ridge) if scaled else ridge


def search(frame, splits):
    if (frame.date.max() > TRAIN_END or not frame.date.is_monotonic_increasing
            or not frame.date.is_unique):
        raise ValueError("Expected ordered development dates")
    arrays = {key: frame[cols].to_numpy(dtype=float) for key, cols in GROUPS.items()}
    y = frame.mean_temp.to_numpy()
    scores = []
    for train, valid in TimeSeriesSplit(n_splits=splits).split(frame):
        fold = []
        for group, scaled, alpha in GRID:
            x = arrays[group]
            model = estimator(scaled, alpha).fit(x[train], y[train])
            fold.append(np.abs(model.predict(x[valid]) - y[valid]).mean())
        scores.append(fold)
    table = pd.DataFrame(GRID, columns=["group", "scaled", "alpha"])
    for i, fold in enumerate(scores, 1):
        table[f"fold_{i}"] = fold
    table["mae"] = np.mean(scores, axis=0)
    return GRID[table.mae.idxmin()], table


def predict(train, valid, config):
    group, scaled, alpha = config
    cols = GROUPS[group]
    model = estimator(scaled, alpha).fit(train[cols], train.mean_temp)
    return model.predict(valid[cols])


def nested(frame):
    results = []
    for fold, (ti, vi) in enumerate(TimeSeriesSplit(n_splits=5).split(frame), 1):
        train, valid = frame.iloc[ti], frame.iloc[vi]
        choice, _ = search(train, 3)
        results.append(pd.DataFrame(dict(
            date=valid.date, fold=fold, choice=str(choice), actual=valid.mean_temp,
            persistence=valid.lag_1, reference=predict(train, valid, REFERENCE),
            selected=predict(train, valid, choice))))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    dev, digest = development()
    choice, grid = search(dev, 5)
    rows = nested(dev)
    errors = rows[["persistence", "reference", "selected"]].sub(rows.actual, axis=0).abs()
    print(digest, choice, grid.mae.min(), errors.mean(), errors.groupby(rows.fold).mean())
    REPORT.mkdir(parents=True, exist_ok=True)
    grid.sort_values("mae").to_csv(REPORT / "grid.csv", index=False, float_format="%.10f")
    rows.to_csv(REPORT / "nested.csv", index=False, float_format="%.10f")
