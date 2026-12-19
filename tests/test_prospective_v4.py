"""Synthetic fixtures only. Never fetch weather or write outside tmp_path."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from thermocast import observations as obs, ledger, prospective as v4

DAY = obs.DAY
START = datetime(2026, 3, 27, 12, 15, tzinfo=timezone.utc)


def payload(day, value=10.0):
    return dict(latitude=51.494, longitude=-0.163, timezone="Europe/London",
                daily_units=dict(time="iso8601", temperature_2m_mean="°C"),
                daily=dict(time=[str(day-i*DAY) for i in range(400, 0, -1)],
                           temperature_2m_mean=[value]*400))


@pytest.fixture(scope="module")
def frozen():
    return v4.frozen_models()


@pytest.fixture
def fixture(tmp_path, monkeypatch, frozen):
    path = tmp_path / "synthetic.sqlite"
    clock = [START]
    data = payload(START.date())
    monkeypatch.setattr(v4, "utcnow", lambda: clock[0])
    monkeypatch.setattr(obs, "utcnow", lambda: clock[0])
    monkeypatch.setattr(v4, "frozen_models", lambda: frozen)

    def get(session, url, **kwargs):
        assert url == obs.ENDPOINT and kwargs["params"] == obs.parameters(clock[0].date())
        assert not kwargs["allow_redirects"] and kwargs["timeout"]
        return type("Response", (), dict(status_code=200, url="synthetic://fixture",
                                          content=json.dumps(data).encode()))

    monkeypatch.setattr(obs.requests.Session, "get", get)
    ledger.initialize(path, v4.manifest(frozen))
    return path, clock, data


@pytest.mark.parametrize("case", ["timezone", "unit", "grid", "gap", "duplicate",
                                  "nonfinite", "boolean", "short", "extreme"])
def test_bad_source(case):
    day = START.date()
    p = payload(day)
    values = p["daily"][obs.VARIABLE]
    if case == "timezone":
        p["timezone"] = "UTC"
    elif case == "unit":
        p["daily_units"][obs.VARIABLE] = "°F"
    elif case == "grid":
        p["latitude"] = 50
    elif case == "gap":
        p["daily"]["time"].pop()
    elif case == "duplicate":
        p["daily"]["time"][-1] = p["daily"]["time"][-2]
    elif case == "short":
        values.pop()
    else:
        values[-1] = {"nonfinite": float("nan"), "boolean": True, "extreme": 95}[case]
    with pytest.raises(ValueError):
        obs.parse(json.dumps(p), day)


def test_dst_and_retained_snapshot(fixture):
    path, clock, data = fixture
    batch = v4.cycle(path)
    assert batch["issued_at"] == batch["snapshot"]["retrieved_utc"] == START.isoformat()
    assert [f["lead_from_observation"] for f in batch["forecasts"]] == [3, 7]
    assert [f["lead_hours"] for f in batch["forecasts"]] == [35.75, 130.75]
    with ledger.connect(path) as db:
        assert db.execute("SELECT raw FROM events WHERE seq=2").fetchone()[0] == json.dumps(data).encode()
    assert v4.midnight(date(2026, 10, 26))-v4.midnight(date(2026, 10, 25)) == DAY + DAY/24
    assert v4.report(path)["leads"][1]["pending"] == 1


def test_missing_and_revision(fixture):
    path, clock, data = fixture
    f = v4.cycle(path)["forecasts"][0]
    clock[0] += 3*DAY
    data.update(payload(clock[0].date()))
    data["daily"][obs.VARIABLE][-1] = None
    data["daily"][obs.VARIABLE][-5] = None
    assert not v4.cycle(path)["scores"]
    row = v4.report(path)["leads"][1]
    assert row["missing_dates"] == [f["target"]] and "mae" not in row
    clock[0] += DAY
    data.update(payload(clock[0].date(), 12))
    assert v4.cycle(path)["scores"][0]["actual"] == 12
    clock[0] += DAY
    data.update(payload(clock[0].date(), 15))
    last = v4.cycle(path)
    assert f["target"] in last["snapshot"]["revised_dates"]
    assert not last["scores"]
    status = v4.report(path)
    row = status["leads"][1]
    assert row["scored"] == 1 and row["missing"] == 0
    assert row["persistence_mae"] == row["persistence_rmse"] == 2
    assert row["mae"] == row["rmse"] == abs(f["prediction"]-12)
    assert row["gain"] == 2-row["mae"]
    assert row["coverage"] == float(f["lower"] <= 12 <= f["upper"])
    assert status["missed_cycles"] == 2 and not status["review_ready"]


@pytest.mark.parametrize("gap,reason", [(1, "incomplete"), (6, "no future"), (400, "no observations")])
def test_ineligible_history(fixture, gap, reason):
    path, _, data = fixture
    values = data["daily"][obs.VARIABLE]
    if gap == 1:
        values[-5] = None
    else:
        values[-gap:] = [None]*gap
    event = v4.cycle(path)
    assert not event["forecasts"] and reason in event["skip"]


def test_stale_origin(fixture):
    path, clock, data = fixture
    v4.cycle(path)
    clock[0] += DAY
    data.update(payload(clock[0].date()))
    data["daily"][obs.VARIABLE][-1] = None
    assert "already used" in v4.cycle(path)["skip"]


def test_window_and_drift(fixture, monkeypatch):
    path, clock, _ = fixture
    clock[0] = START.replace(hour=13)
    with pytest.raises(ValueError, match="window"):
        v4.cycle(path)
    clock[0] = START
    monkeypatch.setattr(v4, "manifest", lambda _: {})
    with pytest.raises(ValueError, match="drift"):
        v4.cycle(path)
    assert v4.report(path)["cycles"] == 0


def test_retrieval_in_future(fixture, monkeypatch):
    path, _, _ = fixture
    monkeypatch.setattr(obs, "utcnow", lambda: START+DAY)
    with pytest.raises(ValueError, match="retrieval clock"):
        v4.cycle(path)
    assert v4.report(path)["cycles"] == 0


def test_concurrent_cycle(fixture):
    path, _, _ = fixture

    def run(_):
        try:
            v4.cycle(path)
            return "ok"
        except ValueError as exc:
            assert "Duplicate day" in str(exc)
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, range(2))) == ["duplicate", "ok"]
    assert v4.report(path)["cycles"] == 1


def test_backup_crash_and_integrity(fixture, tmp_path):
    path, _, _ = fixture
    v4.cycle(path)
    backup = tmp_path / "backup.sqlite"
    ledger.backup(path, backup)
    with pytest.raises(FileExistsError):
        ledger.backup(path, backup)
    # A killed process leaves a hot rollback journal after cache spill.
    code = """
import sqlite3,sys,os
db=sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=2')
db.execute('BEGIN IMMEDIATE')
db.execute('UPDATE checkpoint SET size=999')
db.execute("INSERT INTO events VALUES(3,'bad','{}',zeroblob(2000000),'bad')")
os._exit(17)
"""
    assert subprocess.run([sys.executable, "-c", code, str(path)]).returncode == 17
    with ledger.connect(path, write=True) as db:
        assert len(ledger.verify(db)) == 2
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM events")
    assert v4.report(path) == v4.report(backup)
    with ledger.connect(path, write=True) as db:
        db.execute("DROP TRIGGER prevent_UPDATE")
        db.execute("UPDATE events SET raw=x'00' WHERE seq=2")
    with pytest.raises(ValueError, match="chain"):
        v4.report(path)


def test_wrong_cohort_and_missing_tail(fixture):
    path, _, _ = fixture
    v4.cycle(path)
    with ledger.connect(path, write=True) as db:
        db.execute("DROP TRIGGER prevent_DELETE")
        db.execute("DELETE FROM events WHERE seq=2")
    with pytest.raises(ValueError, match="tail"):
        v4.report(path)


def test_monitor_states(fixture, monkeypatch, tmp_path):
    path, _, _ = fixture
    monkeypatch.delenv("THERMOCAST_V4_DB", raising=False)
    at = AppTest.from_file(Path("app.py").resolve(), default_timeout=30).run()
    at.sidebar.radio[0].set_value("Prospective validation").run()
    assert not at.exception and any("No prospective ledger" in x.value for x in at.info)
    monkeypatch.setenv("THERMOCAST_V4_DB", str(path))
    at.run()
    assert any("No prospective cycles" in x.value for x in at.info)
    v4.cycle(path)
    at.run()
    assert any("Synthetic" in x.value for x in at.warning) and not at.dataframe
    synthetic = tmp_path / "untrusted.sqlite"
    ledger.initialize(synthetic, dict(day="manifest", cohort="synthetic"))
    monkeypatch.setenv("THERMOCAST_V4_DB", str(synthetic))
    at.run()
    assert at.error and not at.exception


def test_network_failure_rolls_back(fixture, monkeypatch):
    path, _, _ = fixture

    def offline(*args, **kwargs):
        raise obs.requests.Timeout("offline")

    monkeypatch.setattr(obs.requests.Session, "get", offline)
    with pytest.raises(obs.requests.Timeout):
        v4.cycle(path)
    assert v4.report(path)["cycles"] == 0


def test_deadline_crossing(fixture, monkeypatch):
    path, _, _ = fixture
    ticks = iter([START, START, START.replace(hour=13)])
    monkeypatch.setattr(v4, "utcnow", lambda: next(ticks))
    with pytest.raises(ValueError, match="window"):
        v4.cycle(path)
    with ledger.connect(path) as db:
        assert len(ledger.verify(db)) == 1


def test_frozen_reproduction(frozen):
    assert v4.manifest(frozen) == v4.manifest(v4.frozen_models())


def test_two_errors_and_inclusive_coverage():
    events = []
    for i, actual in enumerate([9, 13]):
        target = str(START.date()+i*DAY)
        origin = str(START.date()+(i-7)*DAY)
        f = dict(target=target, prediction=10, persistence=9, lower=9, upper=11,
                 lead_from_observation=7, lead_hours=120)
        events.append(dict(origin=origin, forecasts=[f],
                           scores=[dict(origin=origin, target=target, actual=actual)]))
    row = v4.summarize(events, START+5*DAY)[2]
    assert row["mae"] == 2 and row["rmse"] == pytest.approx(5**.5)
    assert row["coverage"] == .5 and row["persistence_rmse"] == pytest.approx(8**.5)
    with pytest.raises(ValueError, match="Duplicate forecast"):
        v4.index(events+events)


def test_cli_backup_round_trip(tmp_path):
    """Exercise the same module entry point as systemd without running a cycle."""
    live = tmp_path / "live.sqlite"
    backup = tmp_path / "manual.sqlite"

    def cli(*args, check=True):
        return subprocess.run(
            [sys.executable, "-m", "thermocast.prospective", *args],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=check, timeout=60,
        )

    initial = json.loads(cli("init", live).stdout)
    assert initial["cycles"] == 0
    assert json.loads(cli("report", live).stdout) == initial

    command = ("backup", live, "--destination", backup)
    assert json.loads(cli(*command).stdout) == initial
    assert backup.is_file() and not backup.samefile(live)
    assert json.loads(cli("report", backup).stdout) == initial
    with ledger.connect(backup) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert len(ledger.verify(db)) == 1  # Only the frozen manifest.

    before = backup.read_bytes()
    retry = cli(*command, check=False)
    assert retry.returncode != 0 and "exists" in retry.stderr.lower()
    assert backup.read_bytes() == before
    assert json.loads(cli("report", live).stdout) == initial
