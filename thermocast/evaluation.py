"""Expanding-window evaluation; model templates remain unfitted."""
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from thermocast.data import FEATURES, TRAIN_END

BASELINES = ('Persistence', 'Seasonal Naive')



def model_templates(advanced=False):

    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )
    }

    if advanced:

        # Ridge Regression experiments
        for alpha in (1.0, 10.0, 100.0):

            models[f"Ridge alpha={alpha}"] = Ridge(
                alpha=alpha
            )

        # Gradient Boosting experiments
        for depth in (2, 3, 5):

            models[f"Gradient Boosting depth={depth}"] = (
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=depth,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=42
                )
            )

    return models



def metrics(actual, pred):
    a, p = np.asarray(actual), np.asarray(pred)
    if a.shape != p.shape or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError('Invalid actual/predicted values or alignment.')
    return {'MAE': float(mean_absolute_error(a, p)), 'RMSE': float(np.sqrt(mean_squared_error(a, p))), 'R2': float(r2_score(a, p))}


def baseline_predictions(frame):
    return {'Persistence': frame['lag_1'].to_numpy(), 'Seasonal Naive': frame['lag_365'].to_numpy()}


def walk_forward(dev, templates, n_splits=5):
    if not dev.date.is_monotonic_increasing or not dev.date.is_unique or dev.date.max() > TRAIN_END:
        raise ValueError('Cross-validation requires ordered development-period rows only.')
    records, predictions, folds = [], [], []
    for fold, (ti, vi) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(dev), 1):
        train, val = dev.iloc[ti], dev.iloc[vi]
        if train.date.max() + pd.Timedelta(days=1) != val.date.min() or np.intersect1d(ti, vi).size:
            raise ValueError('Fold chronology is invalid.')
        folds.append({'Fold': fold, 'Train_Start': train.date.min(), 'Train_End': train.date.max(), 'Train_Rows': len(train), 'Validation_Start': val.date.min(), 'Validation_End': val.date.max(), 'Validation_Rows': len(val)})
        preds = baseline_predictions(val)
        for name, template in templates.items():
            model = clone(template).fit(train[FEATURES], train.mean_temp)
            preds[name] = model.predict(val[FEATURES])
        for name, pred in preds.items():
            records.append({'Fold': fold, 'Model': name, 'Train_Rows': len(train), 'Validation_Rows': len(val), **metrics(val.mean_temp, pred)})
            predictions.append(pd.DataFrame({'Fold': fold, 'Model': name, 'Date': val.date.to_numpy(), 'Actual': val.mean_temp.to_numpy(), 'Predicted': pred}))
    result, out = pd.DataFrame(records), pd.concat(predictions, ignore_index=True)
    if len(result) != n_splits * (len(templates) + 2) or out.duplicated(['Fold', 'Model', 'Date']).any() or result.duplicated(['Fold', 'Model']).any():
        raise ValueError('Incomplete or duplicate evaluation records.')
    return result, out, pd.DataFrame(folds)


def summarize(results):
    summary = results.groupby('Model').agg(Folds=('Fold', 'nunique'), Mean_MAE=('MAE', 'mean'), Std_MAE=('MAE', 'std'), Mean_RMSE=('RMSE', 'mean'), Mean_R2=('R2', 'mean'), Min_MAE=('MAE', 'min'), Max_MAE=('MAE', 'max')).reset_index()
    summary = summary.sort_values(['Mean_MAE', 'Model']).reset_index(drop=True)
    summary.insert(0, 'Rank', np.arange(1, len(summary) + 1))
    pivot = results.pivot(index='Fold', columns='Model', values='MAE')
    if pivot.isna().any().any() or (pivot.Persistence <= 0).any():
        raise ValueError('Missing fold results or zero persistence error; relative skill undefined.')
    p = summary.loc[summary.Model.eq('Persistence'), 'Mean_MAE'].item()
    summary['MAE_Reduction'] = p - summary.Mean_MAE
    summary['Improvement_Percent'] = 100 * summary.MAE_Reduction / p
    improvement = pivot.rsub(pivot.Persistence, axis=0).div(pivot.Persistence, axis=0) * 100
    summary['Folds_Beating_Persistence'] = summary.Model.map((improvement > 0).sum())
    return summary, improvement


def select_champion(summary, templates):
    """MAE-first selection; fall back to persistence if ML fails acceptance rule."""
    eligible = summary[summary.Model.isin(templates) & summary.Improvement_Percent.gt(0) & summary.Folds_Beating_Persistence.ge(3)]
    if eligible.empty:
        return summary.loc[summary.Model.eq('Persistence')].iloc[0]
    return eligible.sort_values(['Mean_MAE', 'Model']).iloc[0]


def evaluate_period(frame, fitted, name):
    preds = baseline_predictions(frame)
    if name not in BASELINES:
        preds[name] = fitted.predict(frame[FEATURES])
    rows, all_preds = [], []
    for method, pred in preds.items():
        rows.append({'Model': method, **metrics(frame.mean_temp, pred)})
        all_preds.append(pd.DataFrame({'Model': method, 'Date': frame.date.to_numpy(), 'Actual': frame.mean_temp.to_numpy(), 'Predicted': pred}))
    result = pd.DataFrame(rows).sort_values('MAE').reset_index(drop=True)
    baseline = result.loc[result.Model.eq('Persistence'), 'MAE'].item()
    result['Improvement_Percent'] = (baseline - result.MAE) / baseline * 100 if baseline > 0 else np.nan
    return result, pd.concat(all_preds, ignore_index=True)


def dm(gains, bandwidth=14, *, horizon=1):
    """Two-sided DM on consecutive daily absolute-loss differences, HLN correction."""
    d = np.asarray(gains, dtype=float)
    n = d.size
    if (d.ndim != 1 or not np.isfinite(d).all()
            or not isinstance(horizon, (int, np.integer))
            or not isinstance(bandwidth, (int, np.integer))
            or not 1 <= horizon < n or not horizon - 1 <= bandwidth < n):
        raise ValueError("Invalid loss series or bandwidth")
    z = d - d.mean()
    variance = z @ z / n
    for k in range(1, bandwidth + 1):
        variance += 2 * (1 - k / (bandwidth + 1)) * (z[k:] @ z[:-k]) / n
    if variance <= 0 or np.ptp(d) == 0:
        return np.nan, np.nan
    correction = (n - horizon) * (n - horizon + 1) / n
    stat = d.mean() * np.sqrt(correction / variance)
    return stat, 2 * t.sf(abs(stat), n - 1)
