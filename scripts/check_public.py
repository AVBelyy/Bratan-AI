#!/usr/bin/env python3
"""Catch common installation artifacts and credentials before they enter Git."""

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

RUNTIME_NAMES = {"options.json", "configuration.yaml", "secrets.yaml",
                 "install.toml", "inventory.toml", "openai.enc"}
RUNTIME_DIRS = {".local", ".storage", "data", "config", "secrets"}
RUNTIME_FILE = re.compile(r"\.(?:db|sqlite\d*|pem|key|log|zip|tar)(?:[-.].*)?$", re.I)
CONTENT_RULES = {
    "private hostname": r"\b(?:[\w-]+\.)+(?:ts\.net|local|lan|internal)\b",
    "OpenAI project key": r"\bsk-(?:proj-|svcacct-)?[a-zA-Z0-9_-]{20,}\b",
    "GitHub credential": r"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b",
    "private key material": r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    "JWT credential": r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b",
    "literal IP address": r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
}
RULES = {message: re.compile(pattern) for message, pattern in CONTENT_RULES.items()}
ENTITY_ID = re.compile(
    r"\b(?:sensor|binary_sensor|light|switch|camera|lock|input_boolean|media_player)\.[a-z0-9_]+\b"
)
FIXTURE_ENTITIES = {"sensor.example_temperature", "light.example_lamp"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def source_errors(path: str, source: bytes) -> set[str]:
    entry = PurePosixPath(path)
    if (
        RUNTIME_FILE.search(entry.name)
        or entry.name.lower() in RUNTIME_NAMES
        or entry.name.startswith(".env")
        or RUNTIME_DIRS.intersection(entry.parts[:-1])
    ):
        return {"installation data path"}
    try:
        contents = source.decode("utf-8")
    except UnicodeDecodeError:
        return {"binary file requires review"}
    if path == "bratan/bratan_ai/web.py":
        # The published, fixed HA Supervisor ingress peer is the same for every install.
        ingress_peer = ".".join(("172", "30", "32", "2"))
        contents = contents.replace(f'SUPERVISOR_PEER = "{ingress_peer}"', "")
    violations = {message for message, pattern in RULES.items() if pattern.search(contents)}
    if any(value not in FIXTURE_ENTITIES for value in ENTITY_ID.findall(contents)):
        violations.add("literal HA entity ID")
    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true", help="Check all reachable commits.")
    args = parser.parse_args()
    refs = git("rev-list", "--all").decode().splitlines() if args.history else [""]
    violations = set()
    for ref in refs:
        names = git("ls-tree", "-r", "-z", "--name-only", ref) if ref else git("ls-files", "-z")
        for path in names.decode().split("\0"):
            if not path:
                continue
            for message in source_errors(path, git("show", f"{ref}:{path}")):
                violations.add((ref[:12], path, message))
    for ref, path, error in sorted(violations):
        print(f"{ref + ' ' if ref else ''}{path}: {error}", file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
