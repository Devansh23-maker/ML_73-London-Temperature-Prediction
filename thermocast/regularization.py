"""Nested direct forecasts on the fixed V3 compact feature set."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thermocast.data import TRAIN_END
from thermocast.evaluation import dm
from thermocast.horizons import HORIZONS, direct
from thermocast.research import GROUPS, development

TINY = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
GRID = TINY + (0.001, 0.01, 0.1, 1, 10, 100, 300, 1000)
COLUMNS = GROUPS["compact"]


def fit(train, alpha):
    regressor = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(StandardScaler(), regressor).fit(train[COLUMNS], train.mean_temp)


def tune(train, h):
    scores = []
    for i, j in TimeSeriesSplit(3, gap=h-1).split(train):
        inner, valid = train.iloc[i], train.iloc[j]
        scores.append([np.abs(fit(inner, a).predict(valid[COLUMNS]) - valid.mean_temp).mean()
                       for a in GRID])
    table = pd.DataFrame(np.transpose(scores), columns=["inner_1", "inner_2", "inner_3"])
    table["mae"] = table.mean(axis=1)
    table["alpha"] = GRID
    return table


def evaluate(frame):
    if frame.date.isna().any() or frame.date.max() > TRAIN_END:
        raise ValueError("Development dates only")
    forecasts, searches, weights = [], [], []
    for h in HORIZONS:
        data = direct(frame, h)
        splits = TimeSeriesSplit(5, test_size=730, gap=h-1)
        for fold, (i, j) in enumerate(splits.split(data), 1):
            train, valid = data.iloc[i], data.iloc[j]
            scores = tune(train, h)
            searches.append(scores.assign(horizon=h, fold=fold, train_end=train.date.max(),
                                          test_start=valid.date.min()))
            choices = {"ols": None, "tiny": GRID[scores.mae.iloc[:len(TINY)].argmin()],
                       "ridge": GRID[scores.mae.argmin()]}
            part = pd.DataFrame(dict(horizon=h, fold=fold, target=valid.date,
                                     origin=valid.date-pd.Timedelta(days=h),
                                     actual=valid.mean_temp, persistence=valid.lag_1))
            for name, alpha in choices.items():
                model = fit(train, alpha)
                part[name] = model.predict(valid[COLUMNS])
                for feature, coef, scale in zip(COLUMNS, model[1].coef_, model[0].scale_):
                    weights.append(dict(horizon=h, fold=fold, model=name, alpha=alpha,
                                        feature=feature, per_sd=coef, training_sd=scale,
                                        per_unit=coef/scale))
            forecasts.append(part)
    return (pd.concat(forecasts, ignore_index=True), pd.concat(searches, ignore_index=True),
            pd.DataFrame(weights))


def summarize(rows, dm_test=False):
    records = []
    for h, group in rows.groupby("horizon"):
        if not group.target.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
            raise ValueError("Expected consecutive target dates")
        models = ["persistence", "ols", "tiny", "ridge"]
        errors = group[models].sub(group.actual, axis=0)
        losses = errors.abs()
        for name in models:
            gain = losses.ols - losses[name]
            record = dict(horizon=h, model=name, days=len(group), mae=losses[name].mean(),
                          rmse=np.sqrt(errors[name].pow(2).mean()), gain_vs_ols=gain.mean(),
                          folds_won_vs_ols=(gain.groupby(group.fold).mean() > 0).sum())
            if dm_test and name != "ols":
                record["dm_vs_ols"], record["p_value"] = dm(gain, horizon=h)
            records.append(record)
    return pd.DataFrame(records)


def run(output, dm_test=False):
    frame, digest = development()
    rows, search, coefficients = evaluate(frame)
    summary = summarize(rows, dm_test)
    folds = rows[["persistence", "ols", "tiny", "ridge"]].sub(rows.actual, axis=0).abs()
    folds = folds.groupby([rows.horizon, rows.fold]).mean().reset_index()
    output.mkdir(parents=True, exist_ok=True)
    for name, table in dict(summary=summary, search=search, coefficients=coefficients,
                            folds=folds, forecasts=rows).items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.13g")
    print(digest, summary.to_string(index=False), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/v3.2"))
    parser.add_argument("--dm", action="store_true", help="Include paired DM tests against OLS")
    args = parser.parse_args()
    run(args.output, args.dm)
