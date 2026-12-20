"""Operator-gated entry point for the disabled GitHub-hosted template."""
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

import requests
from threadpoolctl import threadpool_info

from thermocast import prospective as v4
from thermocast.checkpoint import Store, verify


def preflight():
    if sys.version_info[:3] != (3, 13, 5) or platform.machine() != "x86_64":
        raise ValueError("Unexpected Python or CPU")
    for line in Path("requirements-hosted.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, pin = line.split("==")
            if version(name) != pin:
                raise ValueError(f"Unexpected {name} version")
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not pools or any(p.get("architecture") != "Haswell" or p["num_threads"] != 1
                        for p in pools):
        raise ValueError("Unexpected BLAS runtime")
    expected = json.loads(Path("docs/workflows/v4-manifest.json").read_text())
    if v4.manifest(v4.frozen_models()) != expected:
        raise ValueError("Frozen manifest mismatch")
    return expected


def private_remote(name, token):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name, re.ASCII):
        raise ValueError("Invalid repository")
    response = requests.get(f"https://api.github.com/repos/{name}", timeout=15,
                            headers={"Authorization": f"Bearer {token}"}, allow_redirects=False)
    if response.status_code != 200 or response.json().get("private") is not True:
        raise ValueError("Storage must be private")
    return f"https://github.com/{name}.git"


def collect(store, path, expected, primary, backup, created):
    """No implicit initialization, replay, merging or repair."""
    if primary[0].lower() == backup[0].lower():
        raise ValueError("Separate repositories required")
    tip = store.fetch(*primary)
    if store.fetch(*backup) != tip:
        raise ValueError("Divergent checkpoints require operator recovery")
    store.restore(tip, path, expected)
    status = v4.report(path)
    if not status["live_source"]:
        raise ValueError("Synthetic or unrecognized source")
    now = v4.utcnow()
    if created.date() != now.date() or created > now or now.hour != 12:
        return "Missed window, no catch-up"
    if status["latest"] and status["latest"]["day"] == str(now.date()):
        return "Day already committed"
    v4.cycle(path)
    commit = store.save(path, expected, tip)
    # Write the independent copy first. Any partial success blocks future cycles.
    for remote, token in (backup, primary):
        store.publish(remote, commit, tip, token)
    print("Verified checkpoint", commit, verify(path, expected)["head"])
    return "Committed"


def main():
    expected = preflight()
    if sys.argv[1:] == ["--check"]:
        print("Offline V4 fingerprints verified")
        return
    if (sys.argv[1:] != ["--scheduled"] or os.getenv("GITHUB_EVENT_NAME") != "schedule"
            or os.getenv("GITHUB_RUN_ATTEMPT") != "1" or os.getenv("V4_APPROVED") != "true"):
        raise SystemExit("Scheduled collection disabled")
    if not os.environ.get("PRIMARY_TOKEN") or not os.environ.get("BACKUP_TOKEN"):
        raise ValueError("Missing storage credentials")
    if os.environ["PRIMARY_TOKEN"] == os.environ["BACKUP_TOKEN"]:
        raise ValueError("Independent credentials required")
    remotes = []
    for role in ("PRIMARY", "BACKUP"):
        token = os.environ.pop(role+"_TOKEN")
        remotes.append((private_remote(os.environ[role+"_REPO"], token), token))
    created = datetime.fromisoformat(os.environ["RUN_CREATED_UTC"])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        print(collect(Store(root/"store"), root/"live.sqlite", expected, *remotes, created))


if __name__ == "__main__":
    main()
