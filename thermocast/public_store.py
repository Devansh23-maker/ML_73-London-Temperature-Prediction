"""Public research reports with encrypted, append-only recovery records."""
from base64 import b64encode, b64decode, urlsafe_b64encode
from hashlib import sha256
import json

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from thermocast import ledger, prospective
from thermocast.checkpoint import MAX_BYTES, Store, verify
from thermocast.public_monitor import canonical, read_signed


def keys(secret):
    material = bytes.fromhex(secret)
    if len(material) != 64:
        raise ValueError("Expected two random 32-byte keys")
    return Fernet(urlsafe_b64encode(material[:32])), Ed25519PrivateKey.from_private_bytes(material[32:])


def public_fields(path, expected, info):
    status = prospective.report(path)
    if not status["live_source"]:
        raise ValueError("Do not publish synthetic or unrecognized data")
    latest = status["latest"]
    # Explicit projection. No request, response, URL, environment or free text.
    fields = ("days", "issued", "excluded", "pending", "missing", "scored", "mae", "rmse",
              "persistence_mae", "persistence_rmse", "gain", "coverage", "min_hours", "max_hours")
    leads = [{k: row[k] for k in fields if k in row} for row in status["leads"]]
    return dict(manifest=expected, checkpoint=info, cycles=status["cycles"], leads=leads,
                missed_cycles=status["missed_cycles"], review_ready=status["review_ready"],
                as_of=latest["recorded_utc"] if latest else None,
                attribution="Weather data by Open-Meteo (https://open-meteo.com/), CC BY 4.0. "
                            "Derived ThermoCast metrics. ECMWF and Copernicus where applicable.")


class PublicStore(Store):
    """V4.2 writes only report.json and sealed.ndjson to a fresh data branch."""

    def __init__(self, directory, secret):
        super().__init__(directory)
        self.cipher, self.signer = keys(secret)
        self.public_key = self.signer.public_key().public_bytes_raw().hex()

    def blob(self, commit, name):
        ref = f"{commit}:{name}"
        if int(self.git("cat-file", "-s", ref)) > MAX_BYTES:
            raise ValueError("Oversized checkpoint")
        return self.git("cat-file", "blob", ref)

    def unpack(self, commit):
        report = read_signed(self.blob(commit, "report.json"), self.public_key)
        sealed = self.blob(commit, "sealed.ndjson")
        info = report["checkpoint"]
        if sha256(sealed).hexdigest() != info["sha256"] or sealed.count(b"\n") != info["count"]:
            raise ValueError("Damaged recovery records")
        return report, sealed

    def save(self, path, expected, parent=None):
        info = verify(path, expected)
        records = b""
        with ledger.connect(path) as db:
            if parent:
                prior, records = self.unpack(parent)
                old = prior["checkpoint"]
                prefix = db.execute("SELECT digest FROM events WHERE seq=?", (old["count"],)).fetchone()
                if prefix != (old["head"],) or info["count"] != old["count"]+1:
                    raise ValueError("Invalid ledger extension")
            elif info["count"] != 1:
                raise ValueError("Seed must be empty")
            body, raw = db.execute("SELECT body,raw FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        # Preserve old ciphertext so Git can delta-compress daily additions.
        records += self.cipher.encrypt(canonical([body, b64encode(raw).decode()])) + b"\n"
        if len(records) > MAX_BYTES:
            raise ValueError("Recovery file exceeds storage cap")
        info["sha256"] = sha256(records).hexdigest()
        report = public_fields(path, expected, info)
        signed = dict(report=report, signature=self.signer.sign(canonical(report)).hex())
        return self.commit_files({"report.json": canonical(signed), "sealed.ndjson": records},
                                 info, parent)

    def restore(self, commit, path, expected):
        report, records = self.unpack(commit)
        if report["manifest"] != expected:
            raise ValueError("Manifest mismatch")
        rows = records.splitlines()
        header, raw = json.loads(self.cipher.decrypt(rows[0]))
        if json.loads(header) != expected or raw:
            raise ValueError("Invalid seed")
        ledger.initialize(path, expected)
        with ledger.connect(path, write=True) as db:
            for token in rows[1:]:
                body, encoded = json.loads(self.cipher.decrypt(token))
                event = json.loads(body)
                ledger.append(db, event["day"], event, b64decode(encoded, validate=True))
            ledger.verify(db)
            count, head = db.execute("SELECT size,head FROM checkpoint").fetchone()
            if count != report["cycles"]+1 or head != report["checkpoint"]["head"]:
                raise ValueError("Ledger head mismatch")
