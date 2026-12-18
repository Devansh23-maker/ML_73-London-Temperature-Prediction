"""Score a locked model once on separately supplied 2026 observations.
This does not establish prospectivity or independence by itself.
"""
import argparse
from pathlib import Path
import hashlib
import pandas as pd
from thermocast.data import load_snapshot, validate_history, feature_frame, BENCHMARK_END
from thermocast.predict import load_run
from thermocast.evaluation import evaluate_period
from thermocast.train import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--fresh-csv', required=True, help='date,mean_temp for consecutive days starting 2026-01-01')
    p.add_argument('--data', default='data/london_temperature.csv')
    p.add_argument('--output', required=True)
    p.add_argument('--confirm-unseen', action='store_true', help='Confirm these observations were not used to choose this locked model.')
    a = p.parse_args()
    if not a.confirm_unseen:
        p.error('Confirm the fresh data was not used for selection before scoring.')
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Fresh evaluation output already exists; do not repeatedly tune against it.')
    bundle, lock = load_run(a.run)
    raw, sha = load_snapshot(a.data)
    if sha != lock['dataset_sha256']:
        raise ValueError('Historical data differs from locked training snapshot.')
    fresh_path = Path(a.fresh_csv)
    fresh = validate_history(pd.read_csv(fresh_path))
    if fresh.date.min() != BENCHMARK_END + pd.Timedelta(days=1) or fresh.date.max() > pd.Timestamp('2026-12-31') or len(fresh) < 2:
        raise ValueError('Provide at least two consecutive 2026 observations starting January 1.')
    frame = feature_frame(pd.concat([raw, fresh], ignore_index=True))
    frame = frame.loc[frame.date.gt(BENCHMARK_END)]
    summary, pred = evaluate_period(frame, bundle['model'], bundle['name'])
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / 'fresh_metrics.csv', index=False)
    pred.to_csv(out / 'fresh_predictions.csv', index=False)
    write_json(out / 'fresh_record.json', {'model_sha256': lock['model_sha256'], 'fresh_sha256': hashlib.sha256(fresh_path.read_bytes()).hexdigest(), 'start': str(frame.date.min().date()), 'end': str(frame.date.max().date()), 'rows': len(frame), 'unseen_confirmed_by_user': True, 'caveat': 'Retrospective; real-time data availability not established. Do not tune on these results.'})
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
