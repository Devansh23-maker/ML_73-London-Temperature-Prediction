"""Direct Ridge by lead, with disjoint chronological residual calibration."""
from math import ceil

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from thermocast.data import FEATURES, TRAIN_END
from thermocast.research import REFERENCE, REPORT, development, predict

HORIZONS = (1, 3, 7)
OBSERVED = [name for name in FEATURES if name.startswith(("lag_", "rolling_"))]


def direct(frame, h):
    if h not in HORIZONS or not frame.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Invalid lead or date sequence")
    data = frame.copy()
    data[OBSERVED] = data[OBSERVED].shift(h - 1)
    return data.dropna(subset=OBSERVED)


def partition(train, h, calibration_days=365):
    # Labels must have arrived by the first origin of each subsequent segment.
    end = len(train) - h + 1
    start = end - calibration_days
    if start < h:
        raise ValueError("Insufficient training data")
    return train.iloc[:start-h+1], train.iloc[start:end]


def radius(residuals, coverage=0.9):
    scores = np.sort(np.abs(residuals))
    k = ceil((len(scores) + 1) * coverage)
    if not 0 < coverage < 1 or k > len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration sample or level")
    return scores[k - 1]


def evaluate(frame):
    if frame.date.max() > TRAIN_END:
        raise ValueError("Development only")
    results = []
    for h in HORIZONS:
        data = direct(frame, h)
        for fold, (ti, vi) in enumerate(TimeSeriesSplit(n_splits=5, test_size=730).split(data), 1):
            fit, cal = partition(data.iloc[ti], h)
            valid = data.iloc[vi]
            q = radius(cal.mean_temp - predict(fit, cal, REFERENCE))
            point = predict(fit, valid, REFERENCE)
            results.append(pd.DataFrame(dict(
                horizon=h, fold=fold, origin=valid.date - pd.Timedelta(days=h),
                target=valid.date, actual=valid.mean_temp, persistence=valid.lag_1,
                prediction=point, lower=point-q, upper=point+q)))
    return pd.concat(results, ignore_index=True)


def summarize(rows):
    stats = rows.assign(mae=(rows.actual-rows.prediction).abs(),
                        persistence_mae=(rows.actual-rows.persistence).abs(),
                        coverage=rows.actual.between(rows.lower, rows.upper),
                        width=rows.upper-rows.lower)
    return stats.groupby("horizon")[["mae", "persistence_mae", "coverage", "width"]].mean()


if __name__ == "__main__":
    rows = evaluate(development()[0])
    rows.to_csv(REPORT / "direct.csv", index=False, float_format="%.8f")
    print(summarize(rows))
    summarize(rows).to_csv(REPORT / "horizons.csv", float_format="%.8f")
