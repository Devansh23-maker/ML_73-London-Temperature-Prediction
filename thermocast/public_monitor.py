"""Read-only V4.2 monitoring. No Git credentials or recovery keys."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import requests
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from thermocast.checkpoint import REF

MANIFEST = Path(__file__).resolve().parents[1] / "docs/workflows/v4-manifest.json"
BRANCH = REF.split("/")[-1]
MAX_REPORT = 256_000


def repository(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", name):
        raise ValueError("Expected owner/repository")
    return name.lower()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def read_signed(raw, public_key):
    envelope = json.loads(raw)
    body = envelope["report"]
    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key))
        key.verify(bytes.fromhex(envelope["signature"]), canonical(body))
    except InvalidSignature as exc:
        raise ValueError("Invalid checkpoint signature") from exc
    return body


def download(name):
    url = f"https://raw.githubusercontent.com/{repository(name)}/{BRANCH}/report.json"
    with requests.get(url, timeout=(5, 15), allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            raise ValueError("Report unavailable")
        raw = response.raw.read(MAX_REPORT+1, decode_content=True)
        if len(raw) > MAX_REPORT:
            raise ValueError("Oversized report")
        return raw


def monitor(primary, backup, public_key):
    if repository(primary) == repository(backup):
        raise ValueError("Independent backup required")
    raw = download(primary)
    if raw != download(backup):
        raise ValueError("Public reports disagree")
    report = read_signed(raw, public_key)
    if report["manifest"] != json.loads(MANIFEST.read_text()):
        raise ValueError("Unrecognized cohort")
    if report["cycles"]:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(report["as_of"])
        if age.total_seconds() < 0:
            raise ValueError("Future report")
        report["stale"] = age.total_seconds() > 36*3600
    return report
