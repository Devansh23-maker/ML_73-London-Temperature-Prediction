"""Paired inference on daily, ordered outer-fold errors."""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from thermocast.research import REPORT, development


def climatology(train, dates):
    """Training monthly daily-mean normals, including leap days."""
    normals = train.mean_temp.groupby(train.date.dt.month).mean()
    result = dates.dt.month.map(normals)
    if train.date.max() >= dates.min() or result.isna().any():
        raise ValueError("Need earlier observations covering all requested months")
    return result.to_numpy()


def block_test(gains, block=14, draws=10000, seed=73):
    """Circular moving blocks within equal-length folds. Positive gain favors model."""
    x = np.asarray(gains, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= block <= x.shape[1]:
        raise ValueError("Expected finite folds by days and a valid block length")
    rng = np.random.default_rng(seed)
    n = x.shape[1]
    means = np.zeros(draws)
    for fold in x:
        # Prefix sums avoid materializing draws x days. Truncate the final block.
        prefix = np.r_[0, np.cumsum(np.tile(fold, 2))]
        lengths = np.minimum(block, n - np.arange(0, n, block))
        starts = rng.integers(n, size=(draws, len(lengths)))
        means += (prefix[starts + lengths] - prefix[starts]).sum(axis=1) / x.size
    gain = x.mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    extreme = np.count_nonzero(abs(means - gain) >= abs(gain))
    return dict(block=block, gain=gain, low=lo, high=hi, p=(1 + extreme)/(draws + 1))


def analyze(dev, rows):
    rows = rows.copy()
    normals = []
    for fold, (ti, vi) in enumerate(TimeSeriesSplit(n_splits=5).split(dev), 1):
        valid = dev.iloc[vi]
        part = rows.loc[rows.fold == fold]
        if (not np.array_equal(part.date, valid.date)
                or not np.allclose(part.actual, valid.mean_temp)):
            raise ValueError("Outer predictions misaligned")
        normals.extend(climatology(dev.iloc[ti], valid.date))
    rows["climatology"] = normals
    errors = rows[["persistence", "climatology", "reference", "selected"]].sub(rows.actual, axis=0)
    tests = []
    for baseline, model in [("persistence", "selected"), ("persistence", "reference"),
                            ("reference", "selected")]:
        gains = errors[baseline].abs() - errors[model].abs()
        for length in (7, 14, 30):
            tests.append(dict(baseline=baseline, model=model,
                              **block_test(gains.to_numpy().reshape(5, -1), length)))
    seasons = (rows.date.dt.month % 12 // 3).map(dict(enumerate(["DJF", "MAM", "JJA", "SON"])))
    summary = []
    for season in ["all", *seasons.unique()]:
        part = errors if season == "all" else errors[seasons == season]
        for model, e in part.items():
            summary.append(dict(season=season, model=model, days=len(e), mae=e.abs().mean(),
                                rmse=np.sqrt((e**2).mean()), bias=e.mean()))
    return pd.DataFrame(summary), pd.DataFrame(tests)


if __name__ == "__main__":
    summary, tests = analyze(development()[0], pd.read_csv(REPORT / "nested.csv", parse_dates=["date"]))
    for name, table in [("seasonal", summary), ("bootstrap", tests)]:
        table.to_csv(REPORT / f"{name}.csv", index=False, float_format="%.8f")
        print(table)
