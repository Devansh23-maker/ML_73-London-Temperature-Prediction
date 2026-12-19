from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from scripts.prospective import available, record
from scripts.weather_v3 import UNITS, lagged_candidates
from thermocast.study import daily_normal, dm, evaluate, inputs, REPORT


def test_calendar_alignment():
    train = pd.DataFrame(dict(date=pd.to_datetime(["2019-02-28", "2019-03-01"]), mean_temp=[2, 6]))
    dates = pd.Series(pd.to_datetime(["2020-02-29", "2020-03-01"]))
    assert daily_normal(train, dates).tolist() == [4, 6]
    train.loc[2] = [dates[0], 8]
    assert daily_normal(train, dates + pd.DateOffset(years=4)).tolist() == [8, 6]
    with pytest.raises(ValueError):
        daily_normal(train, dates)


def test_dm_hln_and_symmetry():
    d = np.array([1., 3., 5., -2., 6.])
    assert dm(d, 0)[0] == pytest.approx(d.mean()/d.std(ddof=1)*np.sqrt(len(d)))
    stat, p = dm(d, 2)
    assert dm(-d, 2) == pytest.approx((-stat, p))
    assert np.isnan(dm(np.ones(20))[1])
    with pytest.raises(ValueError):
        dm([np.inf]*20)


def test_archive_cutoff_and_gaps():
    frame = pd.DataFrame({k: np.arange(6.) for k in UNITS})
    frame["date"] = pd.date_range("2012-02-27", periods=6)
    before = lagged_candidates(frame, 1)
    frame.loc[3:, list(UNITS)] = 100
    pd.testing.assert_frame_equal(before.iloc[:4], lagged_candidates(frame, 1).iloc[:4])
    with pytest.raises(ValueError):
        lagged_candidates(frame.drop(index=2), 1)


def test_extrema_and_end_date():
    frame, extra, _ = inputs(None)
    raw = pd.read_csv("data/london_temperature.csv", parse_dates=["date"]).set_index("date")
    np.testing.assert_allclose(frame[extra], raw[["min_temp", "max_temp"]].shift().loc[frame.date])
    frame.loc[frame.index[-1], "date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        evaluate(frame, extra)


@pytest.mark.parametrize("source", ["core", "weather"])
def test_summary_alignment(source):
    table = pd.read_csv(REPORT / source / "metrics.csv")
    folds = pd.read_csv(REPORT / source / "folds.csv").set_index("fold")
    means = table.query("season == 'all'").set_index("model").mae
    np.testing.assert_allclose(means.loc[folds.columns], folds.mean())
    assert means.v2 == pytest.approx(1.37849229)
    assert (table.query("season != 'all'").groupby("model").days.sum() == 3650).all()


NOW = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


def observations():
    frame = pd.read_csv("data/london_temperature.csv").tail(365)
    frame["available_at"] = NOW.isoformat()
    return frame


@pytest.mark.parametrize("release", ["2026-01-02T00:00Z", "2025-12-31T23:00Z", "2026-01-01"])
def test_invalid_release(release):
    frame = observations()
    frame["available_at"] = release
    with pytest.raises(ValueError):
        available(frame.to_csv(index=False).encode(), NOW)


def test_append_only_reconciliation(tmp_path):
    path = tmp_path / "ledger"
    raw = observations().to_csv(index=False).encode()
    event = record(raw, path, NOW)
    first = path.read_bytes()
    assert event["issued_at"] == NOW.isoformat()
    assert len(event["forecasts"][0]["model_sha256"]) == 64
    with pytest.raises(ValueError, match="Duplicate"):
        record(raw, path, NOW)
    later = datetime(2026, 1, 4, 12, tzinfo=timezone.utc)
    new = b"date,mean_temp,available_at\n2026-01-03,2.5,2026-01-04T01:00Z\n"
    scores = record(new, path, later, True)["scores"]
    assert len(scores) == 1
    assert scores[0]["error"] == pytest.approx(event["forecasts"][0]["prediction"] - 2.5)
    assert record(new, path, later, True) is None
    assert path.read_bytes().startswith(first)
    assert len(path.read_text().splitlines()) == 2


def test_concurrent_forecast_writers(tmp_path):
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path

    ledger = tmp_path / "ledger.jsonl"
    input_file = tmp_path / "observations.csv"
    gate = tmp_path / "start"

    observations().to_csv(input_file, index=False)

    worker = """
import sys
import time
from datetime import datetime
from pathlib import Path

from scripts.prospective import record

raw = Path(sys.argv[1]).read_bytes()
ledger = Path(sys.argv[2])
now = datetime.fromisoformat(sys.argv[3])
gate = Path(sys.argv[4])
ready = Path(sys.argv[5])

ready.touch()

while not gate.exists():
    time.sleep(0.02)

try:
    record(raw, ledger, now)
    print("ISSUED")
except ValueError as exc:
    if "Duplicate forecast origin" not in str(exc):
        raise
    print("DUPLICATE")
"""

    processes = []
    ready_files = [
        tmp_path / "ready1",
        tmp_path / "ready2"
    ]

    try:
        for ready in ready_files:
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        worker,
                        str(input_file),
                        str(ledger),
                        NOW.isoformat(),
                        str(gate),
                        str(ready)
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
            )

        deadline = time.monotonic() + 30

        while not all(p.exists() for p in ready_files):
            assert time.monotonic() < deadline
            time.sleep(0.05)

        gate.touch()
        outcomes = []

        for process in processes:
            stdout, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stderr
            outcomes.append(stdout.strip())

        assert sorted(outcomes) == ["DUPLICATE", "ISSUED"]

        events = [
            json.loads(line)
            for line in ledger.read_text().splitlines()
        ]

        assert len(events) == 1
        assert events[0]["forecasts"]

    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()
