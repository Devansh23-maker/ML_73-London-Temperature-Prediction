"""Run the development evaluation, lock selection, fit and benchmark.
Run: python -m thermocast.pipeline --advanced
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import importlib.metadata as md
import joblib
import pandas as pd
from sklearn.base import clone
from thermocast.data import load_snapshot, feature_frame, FEATURES, TRAIN_END, BENCHMARK_END
from thermocast.predict import load_run
from thermocast.evaluation import dm, model_templates, walk_forward, summarize, select_champion, evaluate_period


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')


def train_run(history, fingerprint, output, advanced=False, track=False, explain=False, templates=None, benchmark=True, dm_test=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Output directory must be empty; use a new run directory to preserve the lock.')
    templates = model_templates(advanced) if templates is None else templates
    # Build development features independently of benchmark observations.
    dev = feature_frame(history.loc[history.date.le(TRAIN_END)])
    results, predictions, folds = walk_forward(dev, templates)
    summary, improvements = summarize(results)
    winner = select_champion(summary, templates)
    name = str(winner.Model)
    fitted = clone(templates[name]).fit(dev[FEATURES], dev.mean_temp) if name in templates else None
    results.to_csv(output / 'fold_metrics.csv', index=False)
    predictions.to_csv(output / 'validation_predictions.csv', index=False)
    folds.to_csv(output / 'folds.csv', index=False)
    summary.to_csv(output / 'validation_summary.csv', index=False)
    improvements.to_csv(output / 'fold_improvement.csv')
    if dm_test:
        losses = predictions.assign(loss=(predictions.Actual - predictions.Predicted).abs())
        daily = losses.pivot(index="Date", columns="Model", values="loss")
        if not daily.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError("DM requires consecutive days")
        comparisons = []
        for model in daily.columns.drop("Persistence"):
            gain = daily.Persistence - daily[model]
            stat, p = dm(gain)
            comparisons.append(dict(model=model, baseline="Persistence", gain=gain.mean(),
                                    dm=stat, p_value=p))
        pd.DataFrame(comparisons).to_csv(output / 'dm.csv', index=False)
    # Record the exact fitted artifact and selection before touching benchmark targets.
    joblib.dump({'model': fitted, 'name': name, 'features': FEATURES}, output / 'model.joblib')
    versions = {p: md.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'joblib']}

    lock = {'model': name, 'parameters': fitted.get_params() if fitted is not None else {}, 'features': FEATURES,
            'dataset_sha256': fingerprint, 'model_sha256': hashlib.sha256((output / 'model.joblib').read_bytes()).hexdigest(),
            'development_start': str(dev.date.min().date()), 'development_end': str(dev.date.max().date()),
            'selection_rule': 'Lowest mean fold MAE among ML candidates with positive overall improvement and >=3 fold wins vs persistence; otherwise persistence.',
            'selection_metric': 'Mean fold MAE', 'forecast_horizon_days': 1, 'folds': 5,
            'validation_metrics': {k: float(winner[k]) for k in ['Mean_MAE', 'Std_MAE', 'Mean_RMSE', 'Mean_R2', 'Improvement_Percent']},
            'folds_beating_persistence': int(winner.Folds_Beating_Persistence), 'advanced': advanced,
            'benchmark_used_for_selection': False, 'forecast_contract': 'Retrospective one-day-ahead; assumes observed t-1 daily mean is available. Availability in real time is not verified.',
            'python': platform.python_version(), 'versions': versions}
    write_json(output / 'selection.json', lock)
    # Previously examined period, never called an untouched test.
    if benchmark:
        frame = feature_frame(history)
        historical = frame.loc[frame.date.gt(TRAIN_END) & frame.date.le(BENCHMARK_END)]
        if not historical.empty:
            report, pred = evaluate_period(historical, fitted, name)
            report.to_csv(output / 'historical_benchmark.csv', index=False)
            pred.to_csv(output / 'benchmark_predictions.csv', index=False)
    if explain and fitted is not None:
        from thermocast.explain import save_explanations
        save_explanations(fitted, dev, output)
    if track:
        import mlflow
        mlflow.set_experiment('ThermoCast V2')
        with mlflow.start_run(run_name=name):
            mlflow.log_params({'champion': name, 'advanced': advanced, 'dataset_sha256': fingerprint, 'folds': 5})
            mlflow.log_metrics({k: float(v) for k, v in lock['validation_metrics'].items()})
            mlflow.log_artifacts(str(output))
    return lock, summary



def run_pipeline(
    data_path,
    output,
    *,
    advanced=False,
    download=False,
    track=False,
    explain=False,
    templates=None,
    benchmark=True,
    dm_test=False
):
    """Execute and verify the complete training workflow."""

    # Stage 1: Load and verify the historical dataset.
    history, fingerprint = load_snapshot(data_path, download)

    # Stage 2: Build features, validate, select and train.
    lock, summary = train_run(
        history,
        fingerprint,
        output,
        advanced=advanced,
        track=track,
        explain=explain,
        templates=templates,
        benchmark=benchmark,
        dm_test=dm_test
    )

    # Stage 3: Reload and verify the generated model artifact.
    bundle, verified_lock = load_run(output)

    if verified_lock["dataset_sha256"] != fingerprint:
        raise ValueError("Dataset fingerprint verification failed.")

    if bundle["name"] != lock["model"]:
        raise ValueError("Selected model verification failed.")

    return lock, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/london_temperature.csv')
    p.add_argument('--output', default='artifacts/phase0')
    p.add_argument('--download', action='store_true')
    p.add_argument(
    '--advanced',
    action='store_true',
    help='Evaluate Ridge and Gradient Boosting configurations on development only.'
)
    p.add_argument('--dm', action='store_true', help='Compare development absolute losses with persistence.')
    p.add_argument('--track', action='store_true', help='Log run to MLflow (optional dependency).')
    p.add_argument('--explain', action='store_true', help='Save development SHAP summary (optional dependency).')
    p.add_argument('--no-benchmark', action='store_true', help='Skip historical scoring.')
    args = p.parse_args()
    lock, summary = run_pipeline(
        args.data,
        args.output,
        advanced=args.advanced,
        download=args.download,
        track=args.track,
        explain=args.explain,
        dm_test=args.dm,
        benchmark=not args.no_benchmark
    )
    print(summary.round(4).to_string(index=False))
    print(f"\nSelected: {lock['model']} | outputs: {args.output}")


if __name__ == '__main__':
    main()
