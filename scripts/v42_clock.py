"""Read-only hosted clock diagnostics; never adjust time or issue forecasts."""
import argparse
from datetime import datetime, timedelta, timezone
import os
import subprocess
import time
from pathlib import Path


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=4,
                                env={**os.environ, "LC_ALL": "C"}, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def synchronized(run=command):
    ntp = run("timedatectl", "show", "-p", "NTPSynchronized", "--value")
    # Log only a bounded, known status, not arbitrary command output.
    print("Kernel NTP status:", ntp if ntp in ("yes", "no") else "unavailable", flush=True)
    if ntp == "yes":
        return True
    # Chrony can synchronize independently of systemd's indicator.
    # Require actual synchronization, <=100 ms remaining correction and
    # a selected network source; local/reference-only mode is insufficient.
    ready = run("chronyc", "-n", "waitsync", "1", "0.1", "0", "1")
    if ready is None:
        print("Chrony synchronization/correction not confirmed", flush=True)
        return False
    sources = run("chronyc", "-n", "sources")
    tracking = run("chronyc", "-n", "tracking")
    selected = any(line.startswith(("^* ", "=* ")) for line in (sources or "").splitlines())
    fields = dict(line.split(":", 1) for line in (tracking or "").splitlines() if ":" in line)
    fields = {k.strip(): v.strip() for k, v in fields.items()}
    ref = fields.get("Reference ID", "").split()
    valid_ref = bool(ref and ref[0].upper() not in ("00000000", "7F7F0101"))
    normal = fields.get("Leap status") == "Normal"
    try:
        stratum = int(fields.get("Stratum", "0"))
    except ValueError:
        stratum = 0
    ok = selected and valid_ref and normal and 1 <= stratum <= 15
    print("Chrony external synchronization:", "confirmed" if ok else "not confirmed", flush=True)
    return ok


def verify_clock(probe=synchronized, sleep=time.sleep, attempts=6):
    for attempt in range(1, attempts + 1):
        print(f"Clock verification attempt {attempt}/{attempts}", flush=True)
        if probe():
            print("PASS: synchronized runner clock", flush=True)
            return
        if attempt < attempts:
            sleep(5)
    raise SystemExit("Clock synchronization unverified; collection blocked")


def created_time(raw):
    stamp = datetime.fromisoformat(raw)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("Expected original GitHub UTC run timestamp")
    return stamp


def eligible(created, now=None):
    if created.hour != 12:
        return False
    if now is None:
        return True
    return now.date() == created.date() and created <= now and now.hour == 12


def output_window(ok):
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"eligible={str(ok).lower()}\n")
    print("Eligible issuance window" if ok else "Missed window, no catch-up", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("created", "ready", "check"))
    mode = parser.parse_args().mode
    if mode == "check":
        verify_clock()
        return
    created = created_time(os.environ["RUN_CREATED_UTC"])
    print("Original GitHub UTC run time:", created.isoformat(), flush=True)
    if mode == "created":
        # A server timestamp outside the window is enough to reject a late
        # dispatch without relying on the runner clock or loading secrets.
        output_window(os.environ.get("GITHUB_RUN_ATTEMPT") == "1" and eligible(created))
        return
    verify_clock()
    now = datetime.now(timezone.utc)
    print("Verified runner UTC time:", now.isoformat(), flush=True)
    output_window(eligible(created, now))


if __name__ == "__main__":
    main()
