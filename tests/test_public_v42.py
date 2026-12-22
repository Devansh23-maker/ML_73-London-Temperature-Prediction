"""Synthetic ledgers and local Git only. No network, live seeds or weather."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import secrets

import pytest
from cryptography.fernet import InvalidToken
from streamlit.testing.v1 import AppTest

from scripts import public_v4 as cli
from scripts import hosted_v4
from thermocast import ledger, public_monitor as monitor
from thermocast.checkpoint import REF
from thermocast.public_store import PublicStore

NOW = datetime(2024, 1, 2, 12, 15, tzinfo=timezone.utc)
HEADER = {"day": "manifest", "cohort": "synthetic"}
PRIVATE = "test-only-secret-raw-marker"


def append(path):
    raw = PRIVATE.encode()
    day = str(NOW.date())
    event = dict(day=day, recorded_utc=NOW.isoformat(), scores=[], forecasts=[],
                 snapshot={"raw_sha256": sha256(raw).hexdigest(), "url": "synthetic://test"})
    with ledger.connect(path, write=True) as db:
        ledger.append(db, day, event, raw)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    manifest = tmp_path/"fixture.json"
    manifest.write_text(json.dumps(HEADER))
    monkeypatch.setattr(monitor, "MANIFEST", manifest)
    monkeypatch.setattr(hosted_v4.v4, "cycle", append)
    monkeypatch.setattr(hosted_v4.v4, "utcnow", lambda: NOW)

    def report(path):
        with ledger.connect(path) as db:
            events = ledger.verify(db)[1:]
        return dict(live_source=True, latest=events[-1] if events else None,
                    missed_cycles=0, review_ready=False, cycles=len(events),
                    leads=[dict(days=7, issued=0, scored=0, hidden=PRIVATE)])

    monkeypatch.setattr(hosted_v4.v4, "report", report)
    secret = secrets.token_hex(64)
    store = PublicStore(tmp_path/"seed", secret)
    tip = cli.seed(store, tmp_path/"seed.sqlite", HEADER)
    remotes = []
    for name in ("one", "two"):
        remote = str(tmp_path/name)
        store.git("init", "--bare", "--quiet", remote)
        store.git("push", "--quiet", remote, f"{tip}:{REF}")
        remotes.append((remote, None))
    return secret, remotes


def test_two_copies_restore_and_duplicate(setup, tmp_path, monkeypatch):
    secret, remotes = setup
    store = PublicStore(tmp_path/"run", secret)
    assert hosted_v4.collect(store, tmp_path/"live", HEADER, *remotes, NOW) == "Committed"
    restore = PublicStore(tmp_path/"fresh", secret)
    tip = restore.fetch(*remotes[1])
    assert tip == restore.fetch(*remotes[0])
    assert set(restore.git("ls-tree", "--name-only", tip).split()) == {b"report.json", b"sealed.ndjson"}
    raw = restore.blob(tip, "report.json")
    for data in (raw, restore.blob(tip, "sealed.ndjson")):
        assert PRIVATE.encode() not in data and secret.encode() not in data
    assert b"hidden" not in raw and b"snapshot" not in raw
    path = tmp_path/"copy"
    restore.restore(tip, path, HEADER)
    with ledger.connect(path) as db:
        assert len(ledger.verify(db)) == 2
        assert db.execute("SELECT raw FROM events WHERE seq=2").fetchone()[0] == PRIVATE.encode()
    with pytest.raises(FileExistsError):
        restore.restore(tip, path, HEADER)
    assert "already" in hosted_v4.collect(restore, tmp_path/"again", HEADER, *remotes, NOW)
    monkeypatch.setattr(monitor, "download", lambda _: raw)
    assert monitor.monitor("owner/a", "owner/b", store.public_key)["stale"]


@pytest.mark.parametrize("first_minute", [15, 31, 47])
def test_daily_schedule_opportunities_commit_only_once(setup, tmp_path, monkeypatch, first_minute):
    secret, remotes = setup
    store = PublicStore(tmp_path/"attempts", secret)
    seed = store.fetch(*remotes[0])
    assert seed == store.fetch(*remotes[1])
    for minute in (15, 31, 47):
        if minute < first_minute:
            continue  # No eligible dispatch arrived.
        now = NOW.replace(minute=minute)
        monkeypatch.setattr(hosted_v4.v4, "utcnow", lambda: now)
        result = hosted_v4.collect(store, tmp_path/f"run-{minute}", HEADER, *remotes, now)
        assert result == ("Committed" if minute == first_minute else "Day already committed")
        tip = store.fetch(*remotes[0])
        assert tip != seed and tip == store.fetch(*remotes[1])
        if minute == first_minute:
            committed = tip
        assert tip == committed
    monkeypatch.setattr(hosted_v4.v4, "utcnow", lambda: NOW.replace(hour=13, minute=0))
    assert hosted_v4.collect(store, tmp_path/"late", HEADER, *remotes, NOW) == "Missed window, no catch-up"
    assert committed == store.fetch(*remotes[0]) == store.fetch(*remotes[1])
    path = tmp_path/"final"
    store.restore(committed, path, HEADER)
    with ledger.connect(path) as db:
        assert len(ledger.verify(db)) == 2


def test_crash_after_first_push_and_operator_repair(setup, tmp_path, monkeypatch):
    secret, remotes = setup
    store = PublicStore(tmp_path/"run", secret)
    publish = store.publish

    def interrupt(remote, *args):
        if remote == remotes[0][0]:
            raise InterruptedError
        publish(remote, *args)

    monkeypatch.setattr(store, "publish", interrupt)
    with pytest.raises(InterruptedError):
        hosted_v4.collect(store, tmp_path/"work", HEADER, *remotes, NOW)
    with pytest.raises(ValueError, match="Divergent"):
        hosted_v4.collect(store, tmp_path/"retry", HEADER, *remotes, NOW)
    recovery = PublicStore(tmp_path/"recovery", secret)
    old, new = [recovery.fetch(*remote) for remote in remotes]
    recovery.restore(new, tmp_path/"verified", HEADER)
    recovery.publish(remotes[0][0], new, old)
    assert "already" in hosted_v4.collect(recovery, tmp_path/"next", HEADER, *remotes, NOW)


def test_fail_closed_on_corruption_and_wrong_keys(setup, tmp_path, monkeypatch):
    secret, remotes = setup
    store = PublicStore(tmp_path/"verify", secret)
    tip = store.fetch(*remotes[0])
    raw = store.blob(tip, "report.json")
    envelope = json.loads(raw)
    envelope["report"]["cycles"] = 100
    with pytest.raises(ValueError, match="signature"):
        monitor.read_signed(json.dumps(envelope), store.public_key)
    monkeypatch.setattr(monitor, "download", lambda name: raw if name == "owner/a" else b"{}")
    with pytest.raises(ValueError, match="disagree"):
        monitor.monitor("owner/a", "owner/b", store.public_key)
    wrong = PublicStore(tmp_path/"wrong", secrets.token_hex(32)+secret[64:])
    with pytest.raises(InvalidToken):
        wrong.restore(wrong.fetch(*remotes[1]), tmp_path/"bad", HEADER)
    blob = store.blob
    monkeypatch.setattr(store, "blob", lambda c, n: blob(c, n) if n == "report.json" else b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        store.restore(tip, tmp_path/"bad", HEADER)


@pytest.mark.parametrize("case", ["private", "fork", "missing_rule", "redirect", "ok"])
def test_public_protection_gate(monkeypatch, case):
    def request(url, **kwargs):
        assert not kwargs["allow_redirects"]
        rules = ["non_fast_forward", "deletion", "required_linear_history"]
        if case == "missing_rule":
            rules.remove("deletion")
        result = ([{"type": r} for r in rules] if "/rules/" in url else
                  dict(full_name="owner/repo", visibility="private" if case=="private" else "public",
                       archived=False, disabled=False, fork=case=="fork"))
        return type("Response", (), {"status_code": 301 if case=="redirect" else 200,
                                     "json": lambda self: result})()

    monkeypatch.setattr(cli.requests, "get", request)
    if case == "ok":
        assert cli.protected("owner/repo", "test")[0] == "https://github.com/owner/repo.git"
    else:
        with pytest.raises(ValueError):
            cli.protected("owner/repo", "test")


def test_disabled_and_scheduled_utc(monkeypatch):
    from zoneinfo import ZoneInfo
    template = Path("docs/workflows/public-v4.yml").read_text()
    assert [line.strip() for line in template.splitlines() if line.strip().startswith("- cron:")] == [
        "- cron: '15 12 * * *'", "- cron: '31 12 * * *'", "- cron: '47 12 * * *'"
    ]
    assert [NOW.replace(minute=m).astimezone(ZoneInfo("Asia/Kolkata")).strftime("%H:%M")
            for m in (15, 31, 47)] == ["17:45", "18:01", "18:17"]
    assert "if: ${{ false }}" in template and "workflow_dispatch" not in template
    workflows = Path(".github/workflows")
    writers = [f for f in workflows.glob("*.y*ml")
               if "scripts.public_v4 scheduled" in f.read_text()]
    assert writers == [workflows / "public-v4.yml"]
    expected = template.replace(
        "# Inert template outside Actions discovery. Do not install without approval.",
        "# Scheduled collection remains gated by the v42-public V42_APPROVED variable."
    ).replace(
        'if: ${{ false }}',
        "if: ${{ github.event_name == 'schedule' && github.ref == 'refs/heads/main' }}"
    )
    assert writers[0].read_text() == expected
    assert "workflow_dispatch" not in expected
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("V42_PUBLIC_KEY", "pinned")
    monkeypatch.setattr(cli, "protected", lambda *_: pytest.fail("Unexpected network request"))
    store = type("Store", (), {"public_key": "pinned"})()
    for approval in (None, "false"):
        if approval is None:
            monkeypatch.delenv("V42_APPROVED", raising=False)
        else:
            monkeypatch.setenv("V42_APPROVED", approval)
        with pytest.raises(SystemExit, match="Public collection disabled"):
            cli.scheduled(store, None, None)


def test_dashboard_read_only_empty(setup, tmp_path, monkeypatch):
    secret, remotes = setup
    store = PublicStore(tmp_path/"viewer", secret)
    raw = store.blob(store.fetch(*remotes[0]), "report.json")
    monkeypatch.setattr(monitor, "download", lambda _: raw)
    monkeypatch.setenv("V42_PUBLIC_KEY", store.public_key)
    monkeypatch.setenv("V42_PRIMARY", "owner/a")
    monkeypatch.setenv("V42_BACKUP", "owner/b")
    monkeypatch.delenv("THERMOCAST_V4_DB", raising=False)
    at = AppTest.from_file(Path("app.py").resolve(), default_timeout=45).run()
    at.sidebar.radio[0].set_value("Prospective validation").run()
    assert not at.exception and any("No prospective cycles" in item.value for item in at.info)


@pytest.mark.parametrize("case", ["same_key", "same_repo", "code_repo", "wrong_ref", "retry", "manual"])
def test_scheduled_configuration_must_be_independent(monkeypatch, case):
    config = dict(GITHUB_EVENT_NAME="schedule", GITHUB_RUN_ATTEMPT="1", GITHUB_REF="refs/heads/main",
                  V42_APPROVED="true", V42_PUBLIC_KEY="pinned", GITHUB_REPOSITORY="org/code",
                  PRIMARY_REPO="org/data", BACKUP_REPO="org/mirror",
                  PRIMARY_TOKEN="one", BACKUP_TOKEN="two")
    config.update({"same_key": dict(BACKUP_TOKEN="one"), "same_repo": dict(BACKUP_REPO="ORG/DATA"),
                   "code_repo": dict(PRIMARY_REPO="org/code"), "wrong_ref": dict(GITHUB_REF="refs/heads/pr"),
                   "retry": dict(GITHUB_RUN_ATTEMPT="2"),
                   "manual": dict(GITHUB_EVENT_NAME="workflow_dispatch")}[case])
    for name, value in config.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(cli, "protected", lambda *_: pytest.fail("Unexpected network request"))
    with pytest.raises((ValueError, SystemExit)):
        cli.scheduled(type("Store", (), {"public_key": "pinned"})(), None, None)


def test_dashboard_get_only_no_credentials(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def __enter__(self):
            self.raw = self
            return self

        def __exit__(self, *args):
            pass

        def read(self, size, **kwargs):
            return b"{}"

    def get(url, **kwargs):
        assert not kwargs["allow_redirects"] and "headers" not in kwargs and "auth" not in kwargs
        calls.append(url)
        return Response()

    monkeypatch.setattr(monitor.requests, "get", get)
    assert monitor.download("Owner/repo") == b"{}"
    assert calls == ["https://raw.githubusercontent.com/owner/repo/thermocast-v4-data/report.json"]
    with pytest.raises(ValueError):
        monitor.download("https://untrusted.example/data")
