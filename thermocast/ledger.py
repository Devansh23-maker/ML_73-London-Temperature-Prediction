"""One immutable transaction per day, including the original response."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
import sqlite3


@contextmanager
def connect(path, *, write=False):
    mode = "rw" if write else "ro"
    db = sqlite3.connect(path.resolve().as_uri()+"?mode="+mode, uri=True, timeout=60)
    try:
        if write:
            db.execute("PRAGMA synchronous=FULL")
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


def fingerprint(previous, body, raw):
    return sha256(previous.encode()+body.encode()+sha256(raw).digest()).hexdigest()


def append(db, key, event, raw):
    size, head = db.execute("SELECT size, head FROM checkpoint").fetchone()
    body = json.dumps(event, sort_keys=True, allow_nan=False)
    digest = fingerprint(head, body, raw)
    db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (size+1, key, body, raw, digest))
    db.execute("UPDATE checkpoint SET size=?, head=?", (size+1, digest))


def initialize(path, manifest):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with connect(path, write=True) as db:
        db.execute("CREATE TABLE checkpoint(size INTEGER, head TEXT)")
        db.execute("INSERT INTO checkpoint VALUES(0,'')")
        db.execute("""CREATE TABLE events(seq INTEGER PRIMARY KEY, day TEXT UNIQUE,
                    body TEXT NOT NULL, raw BLOB NOT NULL, digest TEXT NOT NULL)""")
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER prevent_{op} BEFORE {op} ON events
                           BEGIN SELECT RAISE(ABORT,'append only'); END""")
        append(db, "manifest", manifest, b"")


def verify(db):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity failure")
    events, head = [], ""
    for seq, key, body, raw, digest in db.execute("SELECT * FROM events ORDER BY seq"):
        head = fingerprint(head, body, raw)
        if seq != len(events)+1 or head != digest:
            raise ValueError("Ledger chain failure")
        event = json.loads(body)
        if key != event["day"] or (seq > 1 and
                sha256(raw).hexdigest() != event["snapshot"]["raw_sha256"]):
            raise ValueError("Snapshot or date mismatch")
        events.append(event)
    if not events or db.execute("SELECT * FROM checkpoint").fetchall() != [(len(events), head)]:
        raise ValueError("Missing ledger tail or manifest")
    return events


def backup(path, destination):
    """Take a consistent online backup. Never replace a previous checkpoint."""
    with connect(path) as source:
        verify(source)
        fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        target = sqlite3.connect(destination)
        try:
            source.backup(target)
            verify(target)
        finally:
            target.close()
