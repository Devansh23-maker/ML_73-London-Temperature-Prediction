"""V4.2 offline seed/recovery utilities and explicitly gated scheduled collection."""
import argparse
from datetime import datetime
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from scripts.hosted_v4 import collect, preflight
from thermocast import ledger
from thermocast.checkpoint import REF
from thermocast.public_monitor import BRANCH, repository
from thermocast.public_store import PublicStore


def protected(name, token):
    name = repository(name)
    url = f"https://api.github.com/repos/{name}"

    def get(suffix):
        response = requests.get(url+suffix, headers={"Authorization": "Bearer "+token},
                                timeout=15, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError("Cannot confirm public storage protections")
        return response.json()

    repo = get("")
    if (repo["full_name"].lower() != name or repo["visibility"] != "public"
            or repo["fork"] or repo["archived"] or repo["disabled"]):
        raise ValueError("Expected independent public repository")
    rules = {rule["type"] for rule in get("/rules/branches/"+BRANCH)}
    if not {"deletion", "non_fast_forward", "required_linear_history"} <= rules:
        raise ValueError("Missing branch protections")
    return f"https://github.com/{name}.git", token


def scheduled(store, path, expected):
    env = os.environ
    if (env.get("GITHUB_EVENT_NAME") != "schedule" or env.get("GITHUB_RUN_ATTEMPT") != "1"
            or env.get("GITHUB_REF") != "refs/heads/main" or env.get("V42_APPROVED") != "true"
            or env.get("V42_PUBLIC_KEY") != store.public_key):
        raise SystemExit("Public collection disabled")
    names = [repository(env[role+"_REPO"]) for role in ("PRIMARY", "BACKUP")]
    tokens = [env.pop(role+"_TOKEN") for role in ("PRIMARY", "BACKUP")]
    if (len(set(names)) != 2 or env["GITHUB_REPOSITORY"].lower() in names
            or not all(tokens) or tokens[0] == tokens[1]):
        raise ValueError("Require two separate storage repositories and credentials")
    created = datetime.fromisoformat(env["RUN_CREATED_UTC"])
    if created.utcoffset() is None:
        raise ValueError("Missing original UTC run time")
    remotes = [protected(name, token) for name, token in zip(names, tokens)]
    return collect(store, path, expected, *remotes, created)


def seed(store, path, expected):
    ledger.initialize(path, expected)
    commit = store.save(path, expected)
    store.git("update-ref", REF, commit, "")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("scheduled")
    commands.add_parser("seed").add_argument("directory", type=Path)
    recover = commands.add_parser("restore")
    recover.add_argument("repository")
    recover.add_argument("trusted_commit")
    recover.add_argument("destination", type=Path)
    args = parser.parse_args()
    expected = preflight()
    if args.command == "check":
        print("Offline manifest verified")
        return
    secret = os.environ.pop("V42_KEYS")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        store = PublicStore(args.directory if args.command == "seed" else root/"git", secret)
        if args.command == "seed":
            print("Seed", seed(store, root/"seed.sqlite", expected))
            print("V42_PUBLIC_KEY", store.public_key)
        elif args.command == "restore":
            commit = store.fetch(f"https://github.com/{repository(args.repository)}.git")
            if commit != args.trusted_commit:
                raise ValueError("Unexpected remote tip")
            store.restore(commit, args.destination, expected)
            print("Verified", commit)
        else:
            print(scheduled(store, root/"work.sqlite", expected))


if __name__ == "__main__":
    main()
