"""Local bare repositories only. No weather calls or real forecast events."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import subprocess

import pytest

from scripts import hosted_v4 as hosted
from thermocast import ledger
from thermocast.checkpoint import REF, Store, verify

NOW = datetime(2026, 1, 2, 12, 15, tzinfo=timezone.utc)
SYNTHETIC = dict(day="manifest", cohort="synthetic", models={"7": "fixture"})


def append_fixture(path, label="a"):
    raw = label.encode()
    event = dict(day=str(NOW.date()), snapshot=dict(raw_sha256=sha256(raw).hexdigest(),
                                                    url="synthetic://fixture"),
                 forecasts=[], scores=[], skip="synthetic test")
    with ledger.connect(path, write=True) as db:
        ledger.append(db, event["day"], event, raw)


@pytest.fixture
def stores(tmp_path, monkeypatch):
    store = Store(tmp_path/"writer")
    path = tmp_path/"seed.sqlite"
    ledger.initialize(path, SYNTHETIC)
    seed = store.save(path, SYNTHETIC)
    remotes = []
    for name in ("primary", "backup"):
        remote = str(tmp_path/name)
        store.git("init", "--bare", "--quiet", remote)
        store.git("push", "--quiet", remote, f"{seed}:{REF}")
        remotes.append((remote, None))
    monkeypatch.setattr(hosted.v4, "utcnow", lambda: NOW)
    monkeypatch.setattr(hosted.v4, "cycle", append_fixture)

    def synthetic_report(path):
        with ledger.connect(path) as db:
            events = ledger.verify(db)
        return dict(live_source=True, latest=events[-1] if len(events)>1 else None)

    monkeypatch.setattr(hosted.v4, "report", synthetic_report)
    return remotes


def run(root, remotes, created=NOW):
    root.mkdir()
    return hosted.collect(Store(root/"store"), root/"work.sqlite", SYNTHETIC, *remotes, created)


def test_persist_restore_and_duplicate(tmp_path, stores):
    assert run(tmp_path/"one", stores) == "Committed"
    assert run(tmp_path/"two", stores) == "Day already committed"
    store = Store(tmp_path/"fresh")
    primary, backup = stores
    tip = store.fetch(*backup)
    assert store.fetch(*primary) == tip
    restored = tmp_path/"restore.sqlite"
    store.restore(tip, restored, SYNTHETIC)
    assert verify(restored, SYNTHETIC)["count"] == 2
    with pytest.raises(FileExistsError):
        store.restore(tip, restored, SYNTHETIC)
    with pytest.raises(ValueError, match="fingerprint"):
        store.restore(tip, tmp_path/"wrong.sqlite", dict(SYNTHETIC, models={}))


def test_interruption_requires_recovery(tmp_path, stores, monkeypatch):
    primary, backup = stores
    publish = Store.publish

    def interrupt(self, remote, *args):
        if remote == primary[0]:
            raise InterruptedError
        publish(self, remote, *args)

    monkeypatch.setattr(Store, "publish", interrupt)
    with pytest.raises(InterruptedError):
        run(tmp_path/"first", stores)
    with pytest.raises(ValueError, match="Divergent"):
        run(tmp_path/"retry", stores)
    recovery = Store(tmp_path/"recovery")
    parent = recovery.fetch(*primary)
    tip = recovery.fetch(*backup)
    recovery.restore(tip, tmp_path/"safe.sqlite", SYNTHETIC)
    assert verify(tmp_path/"safe.sqlite", SYNTHETIC)["count"] == 2
    publish(recovery, primary[0], tip, parent)
    assert run(tmp_path/"recovered", stores) == "Day already committed"


def test_competing_push_cannot_replace_winner(tmp_path, stores):
    remote, _ = stores[0]
    store = Store(tmp_path/"race")
    parent = store.fetch(remote)
    commits = []
    for label in ("one", "two"):
        path = tmp_path/(label+".sqlite")
        store.restore(parent, path, SYNTHETIC)
        append_fixture(path, label)
        commits.append(store.save(path, SYNTHETIC, parent))
    store.publish(remote, commits[0], parent)
    with pytest.raises(subprocess.CalledProcessError):
        store.publish(remote, commits[1], parent)
    assert store.fetch(remote) == commits[0]


def test_missing_branch_and_corrupt_copy(tmp_path, stores):
    store = Store(tmp_path/"verify")
    tip = store.fetch(*stores[0])
    with pytest.raises(ValueError, match="one new batch"):
        store.save(tmp_path/"seed.sqlite", SYNTHETIC, tip)
    stores[1] = (str(tmp_path/"absent"), None)
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path/"missing", stores)
    assert store.fetch(*stores[0]) == tip
    blob = store.git("hash-object", "-w", "--stdin", data=b"damaged").strip()
    meta = store.git("rev-parse", tip+":checkpoint.json").strip()
    tree = store.git("mktree", data=b"100644 blob "+meta+b"\tcheckpoint.json\n100644 blob "+
                     blob+b"\tledger.sqlite\n").strip()
    bad = store.git("commit-tree", tree, "-m", "fixture").decode().strip()
    with pytest.raises(ValueError, match="checksum"):
        store.restore(bad, tmp_path/"bad.sqlite", SYNTHETIC)


@pytest.mark.parametrize("hours", [1, 24])
def test_late_run_never_calls_cycle(tmp_path, stores, monkeypatch, hours):
    monkeypatch.setattr(hosted.v4, "utcnow", lambda: NOW+timedelta(hours=hours))
    monkeypatch.setattr(hosted.v4, "cycle", lambda _: pytest.fail("backfill"))
    assert "Missed" in run(tmp_path/"late", stores)


def test_runtime_drift(monkeypatch):
    monkeypatch.setattr(hosted.sys, "version_info", (3, 13, 5))
    monkeypatch.setattr(hosted.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hosted, "version", lambda _: "unexpected")
    with pytest.raises(ValueError, match="version"):
        hosted.preflight()


def test_public_remote_rejected(monkeypatch):
    class Response:
        status_code = 200

        def json(self):
            return {"private": False}

    monkeypatch.setattr(hosted.requests, "get", lambda *a, **kw: Response())
    with pytest.raises(ValueError, match="private"):
        hosted.private_remote("demo/public", "fixture")


def test_interrupted_before_first_push_and_same_remote(tmp_path, stores, monkeypatch):
    def crash(path):
        append_fixture(path)
        raise InterruptedError

    monkeypatch.setattr(hosted.v4, "cycle", crash)
    with pytest.raises(InterruptedError):
        run(tmp_path/"crash", stores)
    store = Store(tmp_path/"independent")
    tips = [store.fetch(*remote) for remote in stores]
    assert tips[0] == tips[1] and store.metadata(tips[0])["count"] == 1
    with pytest.raises(ValueError, match="Separate"):
        run(tmp_path/"same", stores[:1]*2)


def test_disabled_template_and_retry_guard(monkeypatch):
    template = (hosted.Path("docs/workflows/hosted-v4.yml")).read_text()
    assert "if: ${{ false }}" in template and "cancel-in-progress: false" in template
    assert "workflow_dispatch" not in template
    monkeypatch.setattr(hosted, "preflight", lambda: SYNTHETIC)
    monkeypatch.setattr(hosted.sys, "argv", ["hosted_v4", "--scheduled"])
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("V4_APPROVED", "true")
    with pytest.raises(SystemExit, match="disabled"):
        hosted.main()


def test_frozen_models_match_reviewed_fingerprints(monkeypatch):
    # Check the equality gate independently of this machine's CPU and Python.
    pins = dict(line.split("==") for line in hosted.Path("requirements-hosted.txt")
                .read_text().splitlines() if "==" in line)
    monkeypatch.setattr(hosted.sys, "version_info", (3, 13, 5))
    monkeypatch.setattr(hosted.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hosted, "version", pins.__getitem__)
    monkeypatch.setattr(hosted, "threadpool_info", lambda: [
        dict(user_api="blas", architecture="Haswell", num_threads=1)])
    monkeypatch.setattr(hosted.v4, "frozen_models", lambda: None)
    monkeypatch.setattr(hosted.v4, "manifest", lambda _: {"models": {"7": "drift"}})
    with pytest.raises(ValueError, match="manifest mismatch"):
        hosted.preflight()
