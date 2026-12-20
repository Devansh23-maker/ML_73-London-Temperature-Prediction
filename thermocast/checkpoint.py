"""Content-checked Git snapshots for a single-writer V4 ledger.

Never check out or run files from a data repository. Only the separately
reviewed bootstrap may create a branch. Routine publication requires both
remote tips and extends their exact common parent.
"""
import base64
from hashlib import sha256
import json
import os
import subprocess

from thermocast import ledger

REF = "refs/heads/thermocast-v4-data"
MAX_BYTES = 80 * 1024 * 1024


def verify(path, expected):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Ledger exceeds the single-blob safety limit")
    with ledger.connect(path) as db:
        events = ledger.verify(db)
        if events[0] != expected:
            raise ValueError("Unexpected model, code, protocol or dataset fingerprint")
        count, head = db.execute("SELECT size, head FROM checkpoint").fetchone()
    return dict(count=count, head=head, sha256=sha256(path.read_bytes()).hexdigest())


class Store:
    """Temporary bare Git repository. All refs are explicit and no worktree is used."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(mode=0o700)
        self.git("init", "--bare", "--quiet")
        self.git("config", "user.name", "ThermoCast checkpoint")
        self.git("config", "user.email", "thermocast@users.noreply.github.com")

    def git(self, *args, data=None, token=None):
        env = dict(PATH=os.environ["PATH"], GIT_CONFIG_NOSYSTEM="1",
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")
        if token:
            auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
            env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                       GIT_CONFIG_VALUE_0="Authorization: Basic " + auth)
        return subprocess.run(["git", *args], cwd=self.directory, env=env, input=data,
                              stdout=subprocess.PIPE, check=True, timeout=120).stdout

    def fetch(self, remote, token=None):
        self.git("fetch", "--quiet", "--depth=2", "--no-tags", remote, REF, token=token)
        return self.git("rev-parse", "FETCH_HEAD").decode().strip()

    def save(self, path, expected, parent=None):
        info = verify(path, expected)
        if parent:
            prior = self.metadata(parent)
            with ledger.connect(path) as db:
                old = db.execute("SELECT digest FROM events WHERE seq=?", (prior["count"],)).fetchone()
            if old != (prior["head"],) or info["count"] != prior["count"]+1:
                raise ValueError("Expected exactly one new batch on the previous ledger")
        elif info["count"] != 1:
            raise ValueError("Bootstrap requires a manifest only")
        return self.commit_files({"checkpoint.json": json.dumps(info, sort_keys=True).encode(),
                                  "ledger.sqlite": path.read_bytes()}, info, parent)

    def commit_files(self, files, info, parent):
        tree = b""
        for name, content in sorted(files.items()):
            blob = self.git("hash-object", "-w", "--stdin", data=content).strip()
            tree += b"100644 blob " + blob + b"\t" + name.encode() + b"\n"
        tree_id = self.git("mktree", data=tree).strip()
        parents = ["-p", parent] if parent else []
        return self.git("commit-tree", tree_id, *parents, "-m",
                        f"V4 checkpoint {info['count']} {info['head']}").decode().strip()

    def metadata(self, commit):
        return json.loads(self.git("cat-file", "blob", f"{commit}:checkpoint.json"))

    def restore(self, commit, path, expected):
        """Restore to a fresh location only. Caller supplies an independently checked tip."""
        blob = f"{commit}:ledger.sqlite"
        info = self.metadata(commit)
        if int(self.git("cat-file", "-s", blob)) > MAX_BYTES:
            raise ValueError("Oversized ledger")
        raw = self.git("cat-file", "blob", blob)
        if sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError("Ledger checksum mismatch")
        with path.open("xb") as output:
            output.write(raw)
        if verify(path, expected) != info:
            raise ValueError("Checkpoint mismatch")

    def publish(self, remote, commit, parent, token=None):
        # The lease also prevents silently recreating a branch deleted mid-run.
        if self.git("rev-parse", f"{commit}^").decode().strip() != parent:
            raise ValueError("Non-fast-forward checkpoint")
        self.git("push", "--quiet", f"--force-with-lease={REF}:{parent}",
                 remote, f"{commit}:{REF}", token=token)
        if self.fetch(remote, token) != commit:
            raise ValueError("Remote confirmation failed")
